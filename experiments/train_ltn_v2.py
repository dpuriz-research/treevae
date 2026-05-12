"""
train_ltn_v2.py — MrVI-LTN with SGLD decoder posterior sampling.

Two-phase training
------------------
Phase 1  Adam (200 epochs)   — identical to train_ltn.py
Phase 2  SGLD (200 epochs)   — encoder frozen; SGLD samples the decoder
                               (gzh + ltn_decoder) to approximate
                               p(θ_dec | X, θ_enc).

After burn-in (50 epochs) a decoder snapshot is saved every 5 epochs,
giving ~30 chain samples.  At inference, leaf probabilities are averaged
across all snapshots (Bayesian model averaging).

Outputs  mrvi_ltn_v2_output/
  model.pt         — full model state + SGLD decoder chain
  z_latents.parquet, h_latents.parquet, psi_means.parquet
  taxa_used.txt, node_order.txt, feature_taxa.csv, metadata.parquet
"""

import argparse
import json
import logging
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--prior",         choices=["gaussian", "mog"], default="gaussian")
parser.add_argument("--warmup",        type=int,   default=200,  help="Adam epochs")
parser.add_argument("--sgld-epochs",   type=int,   default=200,  help="SGLD epochs")
parser.add_argument("--sgld-lr",       type=float, default=1e-5, help="SGLD step size")
parser.add_argument("--sgld-temp",     type=float, default=1.0,  help="Langevin temperature")
parser.add_argument("--sgld-burnin",   type=int,   default=50,   help="SGLD burn-in epochs")
parser.add_argument("--sgld-thinning", type=int,   default=5,    help="Collect every N epochs")
parser.add_argument("--decoder",       type=int,   choices=[1, 2], default=1,
                    help="Decoder version: 1=sample-specific cov, 2=fixed cov")
parser.add_argument("--out",           type=str,   default="mrvi_ltn_v2_output/")
args = parser.parse_args()

USE_MOG   = args.prior == "mog"
PRIOR_STR = "MoG" if USE_MOG else "Isotropic Gaussian"
OUT_DIR   = args.out

# Validate: SGLD only compatible with decoder v1 (fixed covariance)
if args.decoder != 1:
    print("ERROR: SGLD posterior sampling (train_ltn_v2.py) is only compatible with --decoder 1")
    print("       Decoder v1 has fixed covariance; v2 has sample-specific covariance.")
    print("       Use train_ltn.py for decoder v2 (Adam only).")
    exit(1)

device = ("mps"  if torch.backends.mps.is_available() else
          "cuda" if torch.cuda.is_available()          else "cpu")
print(f"Prior: {PRIOR_STR}  |  Device: {device}  |  Output: {OUT_DIR}  |  Decoder: v{args.decoder}")

# ── Imports ───────────────────────────────────────────────────────────────────
from mrvi_ltn.train  import LTNDataset, save_outputs
from mrvi_ltn.model  import MrVILTN
from mrvi_ltn.sgld   import train_v2, save_checkpoint_v2

# ── Dataset ───────────────────────────────────────────────────────────────────
dataset = LTNDataset(
    "curatedMetagenomicData_output",
    nwk_path="metaphlan_tree.nwk",
    top_n=100, rand_n=0,
)
K       = len(dataset.taxa)
n_nodes = len(dataset.node_order)
print(f"Taxa: {K}  Nodes: {n_nodes}  Dataset: {len(dataset):,} samples")

# ── Model ─────────────────────────────────────────────────────────────────────
model = MrVILTN(
    K=K, n_nodes=n_nodes,
    left_mask=dataset.left_mask, parent_mask=dataset.parent_mask,
    L=8, L_u=4,
    n_samples=dataset.n_samples, n_batches=dataset.n_batches,
    n_age_cats=dataset.n_age_cats,
    hidden_dim=32, emb_dim=8, n_heads=2, ltn_rank=4,
    use_mog_prior=USE_MOG, n_mog_components=4,
    decoder_version=args.decoder,
)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Parameters: {n_params:,}")

# ── Training ──────────────────────────────────────────────────────────────────
chain = train_v2(
    model, dataset,
    # Phase 1
    warmup_epochs=args.warmup,
    warmup_lr=2e-3,
    kl_warmup_epochs=20,
    # Phase 2
    sgld_epochs=args.sgld_epochs,
    sgld_lr=args.sgld_lr,
    sgld_temperature=args.sgld_temp,
    sgld_burnin=args.sgld_burnin,
    sgld_thinning=args.sgld_thinning,
    # Common
    batch_size=256,
    device=device,
    output_dir=OUT_DIR,
    print_every=20,
)

expected_samples = max(0, (args.sgld_epochs - args.sgld_burnin) // args.sgld_thinning)
print(f"Chain: {len(chain)} decoder samples  (expected ≈ {expected_samples})")

# ── Save outputs ──────────────────────────────────────────────────────────────
# Latents from the MAP encoder (last Adam state, encoder frozen during SGLD)
save_outputs(model, dataset, output_dir=OUT_DIR, device=device)

# Full checkpoint including the decoder chain
config = dict(
    K=K, n_nodes=n_nodes, L=8, L_u=4,
    n_samples=dataset.n_samples, n_batches=dataset.n_batches,
    n_age_cats=dataset.n_age_cats,
    hidden_dim=32, emb_dim=8, n_heads=2, ltn_rank=4,
    use_mog_prior=USE_MOG, n_mog_components=4,
    decoder_version=args.decoder,
)
sgld_cfg = dict(
    warmup_epochs=args.warmup,
    sgld_epochs=args.sgld_epochs,
    sgld_lr=args.sgld_lr,
    sgld_temperature=args.sgld_temp,
    sgld_burnin=args.sgld_burnin,
    sgld_thinning=args.sgld_thinning,
    n_chain=len(chain),
)

save_checkpoint_v2(model, chain, dataset, config, sgld_cfg, output_dir=OUT_DIR)

# Human-readable training meta
meta = dict(
    prior_type=PRIOR_STR,
    L=8, L_u=4,
    n_epochs_adam=args.warmup,
    lr_adam=2e-3,
    n_epochs_sgld=args.sgld_epochs,
    lr_sgld=args.sgld_lr,
    temperature=args.sgld_temp,
    burnin=args.sgld_burnin,
    thinning=args.sgld_thinning,
    n_chain=len(chain),
    decoder_version=args.decoder,
)
with open(f"{OUT_DIR}/train_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"\nDone.  Outputs → {OUT_DIR}")
print(f"  model.pt   : full model + {len(chain)}-sample decoder chain")
print(f"  z/h/psi    : latents from MAP encoder")
