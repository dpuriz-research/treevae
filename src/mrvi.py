"""
mrvi.py — MrVI for metagenomic relative abundance (full Dirichlet, no hurdle).

Latent structure
----------------
  q(u_n | x_n, s_n)           FiLM encoder        s_n = disease
  z_n = z_base + g(u_n, s_n, age_cat_n)
  h_n = softmax(A_zh(z_n + g_phi(z_n, b_n)))       b_n = study_name
  p(x_n | z_n, b_n) = Dir(h_n * phi)

Subject-aware MoG prior: longitudinal observations from the same subject
share mixture component weights via within-batch scatter-average (zero
extra parameters — no subject embedding table).
"""

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.distributions import Dirichlet, Multinomial
from torch.utils.data import DataLoader

from components import Encoder, EncoderUZ, Decoder, MoGPrior
from dataset import MetagenomicDataset, load_and_preprocess


# ── Model ─────────────────────────────────────────────────────────────────────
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

class MrVI(nn.Module):
    def __init__(
        self,
        N:                int,
        G:                int,
        L:                int   = 16,
        L_u:              Optional[int] = 8,
        n_samples:        int   = 1,
        n_batches:        int   = 1,
        n_age_cats:       int   = 1,
        hidden_dim:       int   = 64,
        encoder_n_layers: int   = 2,
        emb_dim:          int   = 16,
        n_heads:          int   = 2,
        log_phi_init:     float = math.log(200.0),
        use_mog_prior:    bool  = False,
        n_mog_components: int   = 4,
    ):
        super().__init__()
        self.N = N
        self.L            = L
        self.L_u          = L_u if L_u is not None else L
        self.use_mog_prior = use_mog_prior
        
        self.encoder = Encoder(
            G, self.L_u, n_samples,
            hidden_dim=hidden_dim, n_layers=encoder_n_layers,
        )
        self.uz = EncoderUZ(
            L, n_samples, self.L_u, n_age_cats=n_age_cats,
            emb_dim=emb_dim, n_heads=n_heads,
        )
        self.decoder = Decoder(
            G, L, n_batches, emb_dim=emb_dim, n_heads=n_heads,
            log_phi_init=log_phi_init,
        )
        if use_mog_prior:
            self.mog_prior = MoGPrior(self.L_u, K=n_mog_components)

    def reparameterise(self, mu: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        if self.training:
            return mu + torch.randn_like(scale) * scale
        return mu

    def forward(self, x_n, s_n, b_n, subj_n, age_cat_n):
        mu, scale = self.encoder(x_n, s_n)
        u_n = self.reparameterise(mu, scale)

        z_base, eps_n = self.uz(u_n, s_n, age_cat_n)
        z_n = z_base + eps_n

        h_n, phi, _, _ = self.decoder(z_n, b_n)
        alpha_n = h_n * phi + 1e-3

        # Normalize without clamping to preserve relative abundance structure
        x_norm = x_n / (x_n.sum(dim=-1, keepdim=True).clamp(min=1e-8))

        counts = torch.round(x_norm * self.N)

        # Ensure rows sum exactly to N
        diff = self.N - counts.sum(dim=-1, keepdim=True)
        counts[:, 0:1] += diff

        # Exact Dirichlet-Multinomial log likelihood
        recon = -dirichlet_multinomial_log_prob(counts, alpha_n)

        if self.use_mog_prior:
            log_q = (-0.5 * ((u_n - mu) / scale).pow(2)
                     - scale.log() - 0.5 * math.log(2 * math.pi))
            log_p = self.mog_prior.log_prob_subject_aware(u_n, subj_n)
            kl_u  = (log_q - log_p).sum(-1).mean()
        else:
            kl_u = 0.5 * (mu.pow(2) + scale.pow(2) - 1.0 - 2.0 * scale.log()).sum(-1).mean()
        zu_penalty = 0.5 * (eps_n ** 2).sum(-1).mean()

        return recon.mean(), kl_u, zu_penalty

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
        totals = dict(loss=0.0, recon=0.0, kl=0.0, zu=0.0)
        n_seen = 0

        for x_n, s_n, b_n, subj_n, age_cat_n in dataloader:
            x_n, s_n, b_n = x_n.to(device), s_n.to(device), b_n.to(device)
            subj_n    = subj_n.to(device)
            age_cat_n = age_cat_n.to(device)

            optimiser.zero_grad()
            recon, kl_u, zu_penalty = model(x_n, s_n, b_n, subj_n, age_cat_n)
            loss = recon + kl_weight * (kl_u + zu_penalty)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimiser.step()

            totals["loss"]  += loss.item()
            totals["recon"] += recon.item()
            totals["kl"]    += kl_u.item()
            totals["zu"]    += zu_penalty.item()
            n_seen += 1

        scheduler.step()
        avgs = {k: v / n_seen for k, v in totals.items()}
        phi  = model.decoder.log_phi.exp().item()
        history.append({
            "epoch": epoch, "loss": avgs["loss"], "recon": avgs["recon"],
            "kl_u": avgs["kl"], "zu_penalty": avgs["zu"],
            "kl_weight": kl_weight, "phi": phi,
        })

        if epoch % print_every == 0:
            print(f"Epoch {epoch:4d}/{n_epochs} | "
                  f"Loss: {avgs['loss']:.4f} | Recon: {avgs['recon']:.4f} | "
                  f"KL_u: {avgs['kl']:.4f} | z~u: {avgs['zu']:.4f} | "
                  f"phi: {phi:.2f} | KLw: {kl_weight:.2f}")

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
        N = 10000,
        G                = data["X"].shape[1],
        L                = 8,
        L_u              = 4,
        n_samples        = data["n_samples"],
        n_batches        = data["n_batches"],
        n_age_cats       = data["n_age_cats"],
        hidden_dim       = 32,
        encoder_n_layers = 1,
        emb_dim          = 8,
        n_heads          = 2,
        log_phi_init     = math.log(200.0),
    )
    model    = MrVI(**model_config)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    print("\nTraining...")
    history = train_mrvi(model, dataloader, n_epochs=200, lr=2e-3,
                         kl_warmup_epochs=20, device=device, print_every=10)

    print("\nExtracting latents...")
    model.eval()
    def to_device(a): return torch.from_numpy(a).to(device)
    X_t, s_t, subj_t = to_device(X), to_device(s_n), to_device(subj_n)
    age_cat_t = to_device(age_cat_n)

    with torch.no_grad():
        u_all, z_all = model.get_latents(X_t, s_t, age_cat_t)

    out_dir = Path("mrvi_output")
    out_dir.mkdir(exist_ok=True)

    idx = data["abundance"].index
    pd.DataFrame(u_all.cpu().numpy(), index=idx,
                 columns=[f"u_{i}" for i in range(model.L_u)]
                 ).reset_index().to_parquet(out_dir / "u_latents.parquet", index=False)
    pd.DataFrame(z_all.cpu().numpy(), index=idx,
                 columns=[f"z_{i}" for i in range(model.L)]
                 ).reset_index().to_parquet(out_dir / "z_latents.parquet", index=False)
    history.to_csv(out_dir / "training_history.csv", index=False)
    data["taxa_info"].to_csv(out_dir / "feature_taxa.csv", index=False)
    torch.save({"model_state": model.state_dict(), "config": model_config},
               out_dir / "model.pt")

    print(f"\nOutputs saved to {out_dir}/")
    print("  u/z_latents.parquet  — latent representations")
    print("  feature_taxa.csv     — selected taxa (reload for inference)")
    print("  model.pt             — state_dict + config")
