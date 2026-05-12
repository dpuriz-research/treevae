"""
mrvi_hurdle_v2.py — MrVI-Hurdle with improved reconstruction (three fixes).

Improvements over mrvi_hurdle.py
---------------------------------
Fix 1 — Tied gate/decoder logits
    The hurdle gate computes pi_ng = sigmoid(alpha_g - logit_ng) where
    logit_ng = (A_zh v_n)_g is the *same* pre-softmax score used by the
    Dirichlet head.  High Dirichlet mass → low pi (present); low mass →
    high pi (absent).  BCE and the Dirichlet-Multinomial now agree on direction,
    so v_n is no longer detached — both gradients reinforce each other.

Fix 2 — Presence auxiliary loss
    (h_n * (1 − mask)).sum(−1).mean() directly penalises Dirichlet mass
    placed on absent taxa.  This is what the Spearman-r and MSE metrics
    actually measure, and it was never in the original loss.

Fix 3 — Higher phi initialisation
    log_phi_init = log(200) gives stronger early Dirichlet-Multinomial gradients.
"""

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from components import (
    Encoder, EncoderUZ, Decoder, MoGPrior,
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


# ── Hurdle gate v2 ────────────────────────────────────────────────────────────

class HurdleGateV2(nn.Module):
    """
    pi_ng = sigmoid(alpha_g − logit_ng)

    logit_ng = (A_zh v_n)_g  — the decoder's pre-softmax score for taxon g.
    alpha_g  — learnable per-gene threshold; initialised from empirical
               logit(zero_rate_g) so training starts near-calibrated.

    Because the gate uses the decoder's own logits, BCE and the Dirichlet
    pull A_zh in the same direction: large logit → low pi AND high h_n.
    No separate linear projection is needed (zero extra parameters vs v1).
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
        L:                 int   = 16,
        L_u:               Optional[int] = 8,
        n_samples:         int   = 1,
        n_batches:         int   = 1,
        n_age_cats:        int   = 1,
        hidden_dim:        int   = 64,
        encoder_n_layers:  int   = 2,
        emb_dim:           int   = 16,
        n_heads:           int   = 2,
        log_phi_init:      float = math.log(200.0),   # Fix 3: higher init
        hurdle_bce_weight: float = 1.0,
        presence_weight:   float = 0.5,               # Fix 2 weight
        use_mog_prior:     bool  = False,
        n_mog_components:  int   = 4,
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
        self.uz          = EncoderUZ(L, n_samples, self.L_u,
                                     n_age_cats=n_age_cats,
                                     emb_dim=emb_dim, n_heads=n_heads)
        self.decoder     = Decoder(G, L, n_batches, emb_dim=emb_dim,
                                   n_heads=n_heads, log_phi_init=log_phi_init)
        self.hurdle_gate = HurdleGateV2(G)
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

        # Decoder returns logits; gate uses them directly (Fix 1 — no detach)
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

        # Fix 2: penalise Dirichlet mass on absent taxa
        presence_loss = (h_n * (1.0 - mask)).sum(-1).mean()

        if self.use_mog_prior:
            log_q = (-0.5 * ((u_n - mu) / scale).pow(2)
                     - scale.log() - 0.5 * math.log(2 * math.pi))
            log_p = self.mog_prior.log_prob_subject_aware(u_n, subj_n)
            kl_u  = (log_q - log_p).sum(-1).mean()
        else:
            kl_u = 0.5 * (mu.pow(2) + scale.pow(2) - 1.0 - 2.0 * scale.log()).sum(-1).mean()
        zu_penalty = 0.5 * (eps_n ** 2).sum(-1).mean()

        return dm_loss, hurdle_loss, presence_loss, kl_u, zu_penalty

    @torch.no_grad()
    def get_latents(self, x_n, s_n, age_cat_n):
        self.eval()
        mu, _ = self.encoder(x_n, s_n)
        z_base, eps = self.uz(mu, s_n, age_cat_n)
        return mu, z_base + eps

    @torch.no_grad()
    def get_counterfactual(self, x_n, s_n, s_prime, age_cat_n):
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
        return pi_h, 1.0 - pi_h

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
    kl_warmup_epochs: int   = 20,
    weight_decay:     float = 1e-8,
    device:           str   = "cpu",
    print_every:      int   = 10,
) -> pd.DataFrame:
    model     = model.to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=n_epochs, eta_min=lr * 0.1)
    history = []

    for epoch in range(1, n_epochs + 1):
        kl_weight = min(1.0, epoch / kl_warmup_epochs)
        model.train()
        totals = dict(loss=0.0, dm=0.0, hurdle=0.0, presence=0.0,
                      kl=0.0, zu=0.0)
        n_seen = 0

        for x_n, s_n, b_n, subj_n, age_cat_n in dataloader:
            x_n, s_n, b_n = x_n.to(device), s_n.to(device), b_n.to(device)
            subj_n    = subj_n.to(device)
            age_cat_n = age_cat_n.to(device)

            optimiser.zero_grad()
            dm_loss, hurdle_loss, presence_loss, kl_u, zu_penalty = model(
                x_n, s_n, b_n, subj_n, age_cat_n)
            recon = (dm_loss
                     + model.hurdle_bce_weight * hurdle_loss
                     + model.presence_weight   * presence_loss)
            loss  = recon + kl_weight * (kl_u + zu_penalty)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimiser.step()

            totals["loss"]     += loss.item()
            totals["dm"]       += dm_loss.item()
            totals["hurdle"]   += hurdle_loss.item()
            totals["presence"] += presence_loss.item()
            totals["kl"]       += kl_u.item()
            totals["zu"]       += zu_penalty.item()
            n_seen += 1

        scheduler.step()
        avgs = {k: v / n_seen for k, v in totals.items()}
        phi  = model.decoder.log_phi.exp().item()
        history.append({
            "epoch":        epoch,
            "loss":         avgs["loss"],
            "dm_loss":      avgs["dm"],
            "hurdle_loss":  avgs["hurdle"],
            "presence_loss":avgs["presence"],
            "kl_u":         avgs["kl"],
            "zu_penalty":   avgs["zu"],
            "kl_weight":    kl_weight,
            "phi":          phi,
        })

        if epoch % print_every == 0:
            print(f"Epoch {epoch:4d}/{n_epochs} | "
                  f"Loss: {avgs['loss']:.4f} | DM: {avgs['dm']:.4f} | "
                  f"Hurdle: {avgs['hurdle']:.4f} | "
                  f"Presence: {avgs['presence']:.4f} | "
                  f"KL_u: {avgs['kl']:.4f} | phi: {phi:.2f} | "
                  f"KLw: {kl_weight:.2f}")

    return pd.DataFrame(history)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data = load_and_preprocess(Path("curatedMetagenomicData_output"))

    X, s_n, b_n = data["X"], data["s_n"], data["b_n"]
    subj_n, age_cat_n = data["subj_n"], data["age_cat_n"]

    dataset    = MetagenomicDataset(X, s_n, b_n, subj_n, age_cat_n)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True,
                            num_workers=0, pin_memory=True)

    device = ("mps"  if torch.backends.mps.is_available()  else
              "cuda" if torch.cuda.is_available()           else "cpu")
    print(f"\nUsing device: {device}")
    
    model_config = dict(
        G                 = data["X"].shape[1],
        L                 = 8, L_u = 4,
        n_samples         = data["n_samples"],
        n_batches         = data["n_batches"],
        n_age_cats        = data["n_age_cats"],
        hidden_dim        = 32, encoder_n_layers = 1,
        emb_dim           = 8, n_heads = 2,
        log_phi_init      = math.log(200.0),
        hurdle_bce_weight = 1.0,
        presence_weight   = 0.5,
    )
    model = MrVI(**model_config)

    # Initialise per-gene gate thresholds from empirical zero rates
    obs_zero = (X == 0).mean(axis=0).clip(0.01, 0.99)
    with torch.no_grad():
        model.hurdle_gate.gene_logit.copy_(
            torch.from_numpy(
                np.log(obs_zero / (1.0 - obs_zero)).astype(np.float32)))

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    print("\nTraining...")
    history = train_mrvi(model, dataloader, n_epochs=200, lr=2e-3,
                         kl_warmup_epochs=20, device=device, print_every=10)

    print("\nExtracting latents...")
    model.eval()
    def to_device(a): return torch.from_numpy(a).to(device)
    X_t, s_t, b_t = to_device(X), to_device(s_n), to_device(b_n)
    age_cat_t = to_device(age_cat_n)

    with torch.no_grad():
        u_all, z_all        = model.get_latents(X_t, s_t, age_cat_t)
        pi_h_all, p_obs_all = model.get_hurdle_probs(X_t, s_t, b_t, age_cat_t)
        h_all, phi_val      = model.get_dirichlet_mean(X_t, s_t, b_t, age_cat_t)

    out_dir = Path("mrvi_hurdle_v2_output")
    out_dir.mkdir(exist_ok=True)
    idx       = data["abundance"].index
    cols_taxa = data["abundance"].columns

    def save_df(arr, cols, fname):
        pd.DataFrame(arr, index=idx, columns=cols).reset_index().to_parquet(
            out_dir / fname, index=False)

    save_df(u_all.cpu().numpy(), [f"u_{i}" for i in range(model.L_u)], "u_latents.parquet")
    save_df(z_all.cpu().numpy(), [f"z_{i}" for i in range(model.L)],   "z_latents.parquet")
    save_df(pi_h_all.cpu().numpy(), cols_taxa, "pi_h_dropout.parquet")
    save_df(p_obs_all.cpu().numpy(), cols_taxa, "p_obs.parquet")
    save_df(h_all.cpu().numpy(),     cols_taxa, "h_dirichlet_mean.parquet")
    history.to_csv(out_dir / "training_history.csv", index=False)
    data["taxa_info"].to_csv(out_dir / "feature_taxa.csv", index=False)
    torch.save({"model_state": model.state_dict(), "config": model_config},
               out_dir / "model.pt")

    print(f"\nFinal phi: {phi_val.item():.2f}")
    print(f"Outputs saved to {out_dir}/")
