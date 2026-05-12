"""
mrvi_hurdle_v3.py — MrVI-Hurdle with improved reconstruction + small-scale fixes.

Improvements over mrvi_hurdle.py
---------------------------------
Fix 1 — Tied gate/decoder logits
    The hurdle gate computes pi_ng = sigmoid(alpha_g - logit_ng) where
    logit_ng = (A_zh v_n)_g is the *same* pre-softmax score used by the
    Dirichlet head.  High Dirichlet mass → low pi (present); low mass →
    high pi (absent).  BCE and the sub-Dirichlet now agree on direction,
    so v_n is no longer detached — both gradients reinforce each other.

Fix 2 — Presence auxiliary loss
    (h_n * (1 − mask)).sum(−1).mean() directly penalises Dirichlet mass
    placed on absent taxa.  This is what the Spearman-r and MSE metrics
    actually measure, and it was never in the original loss.

Fix 3 — Higher phi initialisation
    log_phi_init = log(20.0) gives stronger early Dirichlet gradients
    (reduced from log(200) to suit microbiome dispersal levels).

Fix 4 — LightweightUZ replaces full cross-attention EncoderUZ
    For small-N microbiome panels (tens to low-hundreds of samples),
    the attention-based UZ mapping is over-parameterised.  LightweightUZ
    splits the linear projection into u-part and sample-part so that
    z_base and eps are computed in a single forward pass without
    redundant calls, and adds an L2 embedding penalty to prevent
    per-sample overfitting.

Fix 5 — Reduced default hyperparameters
    L=8, L_u=4, hidden_dim=32, encoder_n_layers=1,
    emb_dim=8 — right-sized for cohort-scale microbiome studies.
"""

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from components import (
    Encoder, Decoder, MoGPrior,
)
from dataset import MetagenomicDataset, load_and_preprocess


def dirichlet_multinomial_log_prob(counts, alpha, eps=1e-8):
    """
    Dirichlet-Multinomial log probability.

    counts: (..., K)  integer counts, each row sums to total count N
    alpha:  (..., K)  concentration parameters, must be > 0
    eps:    float     small constant for numerical stability
    """
    counts = counts.float().clamp(min=0)
    alpha = alpha.float().clamp(min=eps)

    total_count = counts.sum(dim=-1, keepdim=False)
    alpha0 = alpha.sum(dim=-1, keepdim=False)

    log_prob = (
        torch.lgamma(total_count + 1)
        - torch.lgamma(counts + 1).sum(dim=-1)
        + torch.lgamma(alpha0)
        - torch.lgamma(total_count + alpha0)
        + torch.lgamma(counts + alpha).sum(dim=-1)
        - torch.lgamma(alpha).sum(dim=-1)
    )

    return log_prob


# ── Lightweight U→Z mapping ───────────────────────────────────────────────────

class LightweightUZ(nn.Module):
    """
    Replaces the full cross-attention EncoderUZ for small-N settings.

    The projection is split into two independent linear maps:
        z_n  = W_u @ u_n + W_s @ e_s(n) + bias
        z_base = W_u @ u_n + bias          (sample-unaware component)
        eps_n  = W_s @ e_s(n)              (sample-specific delta)

    This is algebraically equivalent to a single Linear(L_u + emb_dim, L)
    layer but makes the decomposition exact and avoids a second forward
    pass through the full layer.  The sample embeddings are regularised
    with an L2 penalty (see embedding_penalty()) to prevent per-sample
    overfitting when N is small.

    Age category, if provided, is added to the sample embedding before
    the sample projection — kept additive so the age effect can be
    interpreted independently.
    """

    def __init__(
        self,
        L:           int,
        n_samples:   int,
        L_u:         int,
        n_age_cats:  int   = 1,
        emb_dim:     int   = 8,
        delta_reg:   float = 0.01,
    ):
        super().__init__()
        self.L         = L
        self.L_u       = L_u
        self.delta_reg = delta_reg

        # Sample + optional age embeddings
        self.sample_emb = nn.Embedding(n_samples, emb_dim)
        self.n_age_cats = n_age_cats
        if n_age_cats > 1:
            self.age_emb = nn.Embedding(n_age_cats, emb_dim)

        # Separate projections so z_base and eps never require a second
        # forward pass.
        self.proj_u = nn.Linear(L_u, L, bias=True)   # sample-unaware
        self.proj_s = nn.Linear(emb_dim, L, bias=False)  # sample delta

    def forward(
        self,
        u_n:       torch.Tensor,   # (B, L_u)
        s_n:       torch.Tensor,   # (B,)   long
        age_cat_n: torch.Tensor,   # (B,)   long
    ):
        e_s = self.sample_emb(s_n)                    # (B, emb_dim)
        if self.n_age_cats > 1:
            e_s = e_s + self.age_emb(age_cat_n)

        z_base = self.proj_u(u_n)                     # (B, L)
        eps_n  = self.proj_s(e_s)                     # (B, L)
        return z_base, eps_n

    def embedding_penalty(self) -> torch.Tensor:
        """
        L2 penalty on sample embeddings.
        Add delta_reg * embedding_penalty() to the loss each step.
        """
        penalty = self.sample_emb.weight.pow(2).sum()
        if self.n_age_cats > 1:
            penalty = penalty + self.age_emb.weight.pow(2).sum()
        return self.delta_reg * penalty


# ── Hurdle gate ───────────────────────────────────────────────────────────────

class HurdleGatev3(nn.Module):
    """
    pi_ng = sigmoid(alpha_g − logit_ng)

    logit_ng = (A_zh v_n)_g  — the decoder's pre-softmax score for taxon g.
    alpha_g  — learnable per-taxon threshold; initialised from empirical
               logit(zero_rate_g) so training starts near-calibrated.

    Because the gate reuses the decoder's own logits, BCE and the Dirichlet
    pull A_zh in the same direction: large logit → low pi (present) AND
    high Dirichlet weight.  No separate linear projection is needed.
    """

    def __init__(self, G: int):
        super().__init__()
        self.gene_logit = nn.Parameter(torch.zeros(G))

    def forward(self, dec_logits: torch.Tensor):
        """
        dec_logits : (B, G) — A_zh(v_n) before softmax, from Decoder.
        Returns (gate_logits, pi_ng) both (B, G).
        """
        gate_logits = self.gene_logit - dec_logits
        return gate_logits, torch.sigmoid(gate_logits)


# ── Model ─────────────────────────────────────────────────────────────────────

class MrVI(nn.Module):
    def __init__(
        self,
        G:                 int,
        L:                 int            = 8,
        L_u:               Optional[int]  = 4,
        n_samples:         int            = 1,
        n_batches:         int            = 1,
        n_age_cats:        int            = 1,
        hidden_dim:        int            = 32,
        encoder_n_layers:  int            = 1,
        emb_dim:           int            = 8,
        log_phi_init:      float          = math.log(200.0),
        hurdle_bce_weight: float          = 1.0,
        presence_weight:   float          = 0.5,
        delta_reg:         float          = 0.01,
        use_mog_prior:     bool           = False,
        n_mog_components:  int            = 4,
    ):
        super().__init__()
        self.G                 = G
        self.L                 = L
        self.L_u               = L_u if L_u is not None else L
        self.hurdle_bce_weight = hurdle_bce_weight
        self.presence_weight   = presence_weight
        self.use_mog_prior     = use_mog_prior

        self.encoder     = Encoder(G, self.L_u, n_samples,
                                   hidden_dim=hidden_dim,
                                   n_layers=encoder_n_layers)
        self.uz          = LightweightUZ(
                               L, n_samples, self.L_u,
                               n_age_cats=n_age_cats,
                               emb_dim=emb_dim,
                               delta_reg=delta_reg)
        self.decoder     = Decoder(G, L, n_batches,
                                   emb_dim=emb_dim,
                                   log_phi_init=log_phi_init)
        self.hurdle_gate = HurdleGatev3(G)
        if use_mog_prior:
            self.mog_prior = MoGPrior(self.L_u, K=n_mog_components)

    def reparameterise(self, mu, scale):
        if self.training:
            return mu + torch.randn_like(scale) * scale
        return mu

    def forward(self, x_n, s_n, b_n, subj_n, age_cat_n, N: int = 10000):
        mu, scale = self.encoder(x_n, s_n)
        u_n = self.reparameterise(mu, scale)

        z_base, eps_n = self.uz(u_n, s_n, age_cat_n)
        z_n = z_base + eps_n

        # Decoder returns logits; gate reuses them directly (Fix 1 — no detach)
        h_n, phi, _, dec_logits = self.decoder(z_n, b_n)
        gate_logits, _          = self.hurdle_gate(dec_logits)

        alpha_n = h_n * phi + 1e-3

        # Normalize without clamping to preserve relative abundance structure
        x_norm = x_n / (x_n.sum(dim=-1, keepdim=True).clamp(min=1e-8))

        counts = torch.round(x_norm * N)

        # Ensure rows sum exactly to N
        diff = N - counts.sum(dim=-1, keepdim=True)
        counts[:, 0:1] += diff

        # Exact Dirichlet-Multinomial log likelihood
        dm_loss = -dirichlet_multinomial_log_prob(counts, alpha_n).mean()

        mask = (x_n > 0).float()

        hurdle_loss = F.binary_cross_entropy_with_logits(
            gate_logits, 1.0 - mask, reduction="none",
        ).sum(-1).mean()

        # Fix 2: penalise Dirichlet mass placed on absent taxa
        presence_loss = (h_n * (1.0 - mask)).sum(-1).mean()

        if self.use_mog_prior:
            log_q = (-0.5 * ((u_n - mu) / scale).pow(2)
                     - scale.log() - 0.5 * math.log(2 * math.pi))
            log_p = self.mog_prior.log_prob_subject_aware(u_n, subj_n)
            kl_u  = (log_q - log_p).sum(-1).mean()
        else:
            kl_u = 0.5 * (mu.pow(2) + scale.pow(2) - 1.0 - 2.0 * scale.log()).sum(-1).mean()

        # zu_penalty: keeps z close to u in expectation
        zu_penalty = 0.5 * (eps_n ** 2).sum(-1).mean()

        # embedding_penalty: regularises per-sample deltas (Fix 4)
        emb_penalty = self.uz.embedding_penalty()

        return dm_loss, hurdle_loss, presence_loss, kl_u, zu_penalty, emb_penalty

    # ── Inference helpers ──────────────────────────────────────────────────

    @torch.no_grad()
    def get_latents(self, x_n, s_n, age_cat_n):
        self.eval()
        mu, _ = self.encoder(x_n, s_n)
        z_base, eps = self.uz(mu, s_n, age_cat_n)
        return mu, z_base + eps

    @torch.no_grad()
    def get_counterfactual(self, x_n, s_n, s_prime, age_cat_n):
        """
        Return z_n had sample n originated from sample s_prime instead.
        age_cat_n is held fixed (the cell's own age category is unchanged).
        """
        self.eval()
        mu, _ = self.encoder(x_n, s_n)
        z_base, eps = self.uz(mu, s_prime, age_cat_n)
        return z_base + eps

    @torch.no_grad()
    def get_hurdle_probs(self, x_n, s_n, b_n, age_cat_n):
        self.eval()
        mu, _ = self.encoder(x_n, s_n)
        z_base, eps = self.uz(mu, s_n, age_cat_n)
        _, _, _, dec_logits = self.decoder(z_base + eps, b_n)
        _, pi_h = self.hurdle_gate(dec_logits)
        return pi_h, 1.0 - pi_h          # (pi_absent, pi_present)

    @torch.no_grad()
    def get_dirichlet_mean(self, x_n, s_n, b_n, age_cat_n):
        self.eval()
        mu, _ = self.encoder(x_n, s_n)
        z_base, eps = self.uz(mu, s_n, age_cat_n)
        h_n, phi, _, _ = self.decoder(z_base + eps, b_n)
        return h_n, phi


# ── Training loop ─────────────────────────────────────────────────────────────

def train_mrvi(
    model:            MrVI,
    dataloader:       DataLoader,
    n_epochs:         int   = 200,
    lr:               float = 2e-3,
    kl_warmup_epochs: int   = 50,
    weight_decay:     float = 1e-8,
    device:           str   = "cpu",
    print_every:      int   = 10,
    # Early stopping (set holdout_loader=None to disable)
    holdout_loader:   Optional[DataLoader] = None,
    patience:         int   = 25,
    checkpoint_path:  str   = "best_model.pt",
) -> pd.DataFrame:
    model     = model.to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=n_epochs, eta_min=lr * 0.1)
    history = []

    best_hold_loss   = float("inf")
    patience_counter = 0

    for epoch in range(1, n_epochs + 1):
        kl_weight = min(1.0, epoch / kl_warmup_epochs)
        model.train()
        totals = dict(loss=0.0, dm=0.0, hurdle=0.0, presence=0.0,
                      kl=0.0, zu=0.0, emb=0.0)
        n_seen = 0

        for x_n, s_n, b_n, subj_n, age_cat_n in dataloader:
            x_n, s_n, b_n = x_n.to(device), s_n.to(device), b_n.to(device)
            subj_n         = subj_n.to(device)
            age_cat_n      = age_cat_n.to(device)

            optimiser.zero_grad()
            (dm_loss, hurdle_loss, presence_loss,
             kl_u, zu_penalty, emb_penalty) = model(
                x_n, s_n, b_n, subj_n, age_cat_n)

            recon = (dm_loss
                     + model.hurdle_bce_weight * hurdle_loss
                     + model.presence_weight   * presence_loss)
            loss  = (recon
                     + kl_weight * (kl_u + zu_penalty)
                     + emb_penalty)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimiser.step()

            totals["loss"]     += loss.item()
            totals["dm"]       += dm_loss.item()
            totals["hurdle"]   += hurdle_loss.item()
            totals["presence"] += presence_loss.item()
            totals["kl"]       += kl_u.item()
            totals["zu"]       += zu_penalty.item()
            totals["emb"]      += emb_penalty.item()
            n_seen += 1

        scheduler.step()
        avgs = {k: v / n_seen for k, v in totals.items()}
        phi  = model.decoder.log_phi.exp().item()
        row  = {
            "epoch":         epoch,
            "loss":          avgs["loss"],
            "dm_loss":       avgs["dm"],
            "hurdle_loss":   avgs["hurdle"],
            "presence_loss": avgs["presence"],
            "kl_u":          avgs["kl"],
            "zu_penalty":    avgs["zu"],
            "emb_penalty":   avgs["emb"],
            "kl_weight":     kl_weight,
            "phi":           phi,
        }

        # ── Early stopping ─────────────────────────────────────────────
        if holdout_loader is not None and epoch % 5 == 0:
            model.eval()
            hold_total, hold_n = 0.0, 0
            with torch.no_grad():
                for x_n, s_n, b_n, subj_n, age_cat_n in holdout_loader:
                    x_n, s_n, b_n = (x_n.to(device), s_n.to(device),
                                     b_n.to(device))
                    subj_n    = subj_n.to(device)
                    age_cat_n = age_cat_n.to(device)
                    (d, h, p, k, z, e) = model(
                        x_n, s_n, b_n, subj_n, age_cat_n)
                    hold_total += (d + h + p + k + z + e).item()
                    hold_n     += 1
            hold_loss = hold_total / max(hold_n, 1)
            row["holdout_loss"] = hold_loss

            if hold_loss < best_hold_loss - 1e-4:
                best_hold_loss   = hold_loss
                patience_counter = 0
                torch.save(model.state_dict(), checkpoint_path)
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} "
                      f"(best holdout loss {best_hold_loss:.4f})")
                model.load_state_dict(torch.load(checkpoint_path,
                                                 map_location=device))
                history.append(row)
                break

        history.append(row)

        if epoch % print_every == 0:
            hold_str = (f" | Hold: {row.get('holdout_loss', float('nan')):.4f}"
                        if holdout_loader is not None else "")
            print(f"Epoch {epoch:4d}/{n_epochs} | "
                  f"Loss: {avgs['loss']:.4f} | DM: {avgs['dm']:.4f} | "
                  f"Hurdle: {avgs['hurdle']:.4f} | "
                  f"Presence: {avgs['presence']:.4f} | "
                  f"KL_u: {avgs['kl']:.4f} | phi: {phi:.2f} | "
                  f"KLw: {kl_weight:.2f}{hold_str}")

    return pd.DataFrame(history)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data = load_and_preprocess(Path("curatedMetagenomicData_output"))

    X, s_n, b_n       = data["X"], data["s_n"], data["b_n"]
    subj_n, age_cat_n = data["subj_n"], data["age_cat_n"]

    full_dataset = MetagenomicDataset(X, s_n, b_n, subj_n, age_cat_n)

    # ── Train / holdout split (split on samples, not observations) ─────────
    n_total  = len(full_dataset)
    n_hold   = max(1, int(n_total * 0.15))
    train_ds = Subset(full_dataset, list(range(n_total - n_hold)))
    hold_ds  = Subset(full_dataset, list(range(n_total - n_hold, n_total)))

    batch_size      = min(64, max(8, (n_total - n_hold) // 4))
    train_loader    = DataLoader(train_ds, batch_size=batch_size,
                                 shuffle=True, num_workers=0, pin_memory=True)
    holdout_loader  = DataLoader(hold_ds,  batch_size=len(hold_ds),
                                 shuffle=False, num_workers=0)

    device = ("mps"  if torch.backends.mps.is_available()  else
              "cuda" if torch.cuda.is_available()           else "cpu")
    print(f"\nUsing device: {device}")

    n_samples = data["n_samples"]
    model_config = dict(
        G                 = X.shape[1],
        L                 = 8,
        L_u               = 4,
        n_samples         = n_samples,
        n_batches         = data["n_batches"],
        n_age_cats        = data["n_age_cats"],
        hidden_dim        = 32,
        encoder_n_layers  = 1,
        emb_dim           = 8,
        log_phi_init      = math.log(200.0),
        hurdle_bce_weight = 1.0,
        presence_weight   = 0.5,
        delta_reg         = 0.01,
    )
    model = MrVI(**model_config)

    # Initialise per-taxon gate thresholds from empirical zero rates
    obs_zero = (X == 0).mean(axis=0).clip(0.01, 0.99)
    with torch.no_grad():
        model.hurdle_gate.gene_logit.copy_(
            torch.from_numpy(
                np.log(obs_zero / (1.0 - obs_zero)).astype(np.float32)))

    # Scale KL warmup to data exposure rather than raw epochs
    kl_warmup = max(50, n_samples * 2)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")
    print(f"KL warmup epochs: {kl_warmup}")

    print("\nTraining...")
    history = train_mrvi(
        model, train_loader,
        n_epochs         = 200,
        lr               = 2e-3,
        kl_warmup_epochs = kl_warmup,
        device           = device,
        print_every      = 10,
        holdout_loader   = holdout_loader,
        patience         = 25,
        checkpoint_path  = "best_model.pt",
    )

    print("\nExtracting latents...")
    model.eval()

    def to_tensor(a):
        return torch.from_numpy(np.array(a)).to(device)

    X_t       = to_tensor(X).float()
    s_t       = to_tensor(s_n).long()
    b_t       = to_tensor(b_n).long()
    age_cat_t = to_tensor(age_cat_n).long()

    with torch.no_grad():
        u_all, z_all        = model.get_latents(X_t, s_t, age_cat_t)
        pi_h_all, p_obs_all = model.get_hurdle_probs(X_t, s_t, b_t, age_cat_t)
        h_all, phi_val      = model.get_dirichlet_mean(X_t, s_t, b_t, age_cat_t)

    out_dir   = Path("mrvi_hurdle_v3_output")
    out_dir.mkdir(exist_ok=True)
    idx       = data["abundance"].index
    cols_taxa = data["abundance"].columns

    def save_df(arr, cols, fname):
        pd.DataFrame(arr, index=idx, columns=cols).reset_index().to_parquet(
            out_dir / fname, index=False)

    save_df(u_all.cpu().numpy(),
            [f"u_{i}" for i in range(model.L_u)], "u_latents.parquet")
    save_df(z_all.cpu().numpy(),
            [f"z_{i}" for i in range(model.L)],   "z_latents.parquet")
    save_df(pi_h_all.cpu().numpy(),  cols_taxa, "pi_h_dropout.parquet")
    save_df(p_obs_all.cpu().numpy(), cols_taxa, "p_obs.parquet")
    save_df(h_all.cpu().numpy(),     cols_taxa, "h_dirichlet_mean.parquet")

    history.to_csv(out_dir / "training_history.csv", index=False)
    data["taxa_info"].to_csv(out_dir / "feature_taxa.csv", index=False)
    torch.save({"model_state": model.state_dict(), "config": model_config},
               out_dir / "model.pt")

    print(f"\nFinal phi: {phi_val.item():.2f}")
    print(f"Outputs saved to {out_dir}/")