"""
retrain_all.py
Retrains all 7 MrVI variants from scratch and saves outputs to their
respective directories, overwriting previous checkpoints.

Models:
  MrVI            → mrvi_output/
  Hurdle-v2       → mrvi_hurdle_v2_output/
  Hurdle-v3       → mrvi_hurdle_v3_output/
  MrVI-LTN (v1)   → mrvi_ltn_v1_output/         (fixed covariance)
  MrVI-LTN (v2)   → mrvi_ltn_v2_output/         (sample-specific covariance, Adam-only)
  LTN-SGLD (v1)   → mrvi_ltn_sgld_output/       (SGLD on fixed cov, tighter chain)

Decoder versions:
  v1 = Fixed population covariance (simpler, recommended for SGLD)
  v2 = Sample-specific covariance (flexible, Adam-only, skip SGLD)

Usage:
    python retrain_all.py --prior gaussian          (default)
    python retrain_all.py --prior mog
    python retrain_all.py --skip-sgld              (skip the SGLD phase)
    python retrain_all.py --sgld-lr 5e-6 --sgld-temp 0.3
"""

import argparse, importlib, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, ".")

parser = argparse.ArgumentParser()
parser.add_argument("--prior",      choices=["gaussian", "mog"], default="gaussian")
parser.add_argument("--skip-sgld",  action="store_true",
                    help="Skip the LTN-SGLD phase (saves ~1–2 h)")
parser.add_argument("--sgld-lr",    type=float, default=5e-6,
                    help="SGLD step size (default: 5e-6, tighter than train_ltn_v2 default)")
parser.add_argument("--sgld-temp",  type=float, default=0.3,
                    help="Langevin temperature (default: 0.3, tighter chain than T=1)")
parser.add_argument("--sgld-epochs",type=int,   default=200)
parser.add_argument("--sgld-burnin",type=int,   default=50)
parser.add_argument("--sgld-thin",  type=int,   default=5)
args = parser.parse_args()
USE_MOG   = args.prior == "mog"
PRIOR_STR = "MoG" if USE_MOG else "Isotropic Gaussian"
print(f"\nPrior: {PRIOR_STR}  |  SGLD: {'disabled' if args.skip_sgld else f'lr={args.sgld_lr}, T={args.sgld_temp}'}")

from dataset import MetagenomicDataset, load_and_preprocess

device = ("mps"  if torch.backends.mps.is_available()  else
          "cuda" if torch.cuda.is_available()           else "cpu")
print(f"Device: {device}")

# ═══════════════════════════════════════════════════════════════════════════════
# Shared data — all models use the top-100 taxa present in the phylogenetic tree
# ═══════════════════════════════════════════════════════════════════════════════

from mrvi_ltn.tree import get_tree_taxa
tree_universe = get_tree_taxa("metaphlan_tree.nwk")

data      = load_and_preprocess("curatedMetagenomicData_output", top_n=100, rand_n=0,
                                 taxa_universe=tree_universe)
X         = data["X"]
s_n       = data["s_n"]
b_n       = data["b_n"]
subj_n    = data["subj_n"]
age_cat_n = data["age_cat_n"]
idx       = data["abundance"].index
cols_taxa = data["abundance"].columns

full_ds = MetagenomicDataset(X, s_n, b_n, subj_n, age_cat_n)
dl_full = DataLoader(full_ds, batch_size=256, shuffle=True, num_workers=0, pin_memory=False)

def to_t(a): return torch.from_numpy(a).to(device)

X_t, s_t, b_t = to_t(X), to_t(s_n), to_t(b_n)
age_cat_t = to_t(age_cat_n)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. MrVI (Dirichlet)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print(f"Training MrVI  [{PRIOR_STR} prior] …")
print("="*60)

mrvi_mod = importlib.import_module("mrvi")
model_config_mrvi = dict(N=10000,
    G=X.shape[1], L=8, L_u=4,
    n_samples=data["n_samples"], n_batches=data["n_batches"],
    n_age_cats=data["n_age_cats"],
    hidden_dim=32, encoder_n_layers=1, emb_dim=8, n_heads=2,
    log_phi_init=math.log(200.0),
    use_mog_prior=USE_MOG, n_mog_components=4,
    prior_type=PRIOR_STR,   # metadata only — not a model param
)
_model_init = {k: v for k, v in model_config_mrvi.items() if k != "prior_type"}
model = mrvi_mod.MrVI(**_model_init)
print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

history = mrvi_mod.train_mrvi(model, dl_full, n_epochs=200, lr=2e-3,
                               kl_warmup_epochs=20, device=device, print_every=20)

model.eval()
with torch.no_grad():
    u_all, z_all = model.get_latents(X_t, s_t, age_cat_t)

out = Path("mrvi_output"); out.mkdir(exist_ok=True)
pd.DataFrame(u_all.cpu().numpy(), index=idx,
             columns=[f"u_{i}" for i in range(model.L_u)]
             ).reset_index().to_parquet(out / "u_latents.parquet", index=False)
pd.DataFrame(z_all.cpu().numpy(), index=idx,
             columns=[f"z_{i}" for i in range(model.L)]
             ).reset_index().to_parquet(out / "z_latents.parquet", index=False)
history.to_csv(out / "training_history.csv", index=False)
data["taxa_info"].to_csv(out / "feature_taxa.csv", index=False)
torch.save({"model_state": model.state_dict(), "config": model_config_mrvi,
            "n_epochs": 200, "lr": 2e-3, "batch_size": 256}, out / "model.pt")
print(f"Saved → {out}/")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. Hurdle-v2
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print(f"Training Hurdle-v2  [{PRIOR_STR} prior] …")
print("="*60)

h2_mod = importlib.import_module("mrvi_hurdle_v2")
model_config_h2 = dict(
    G=X.shape[1], L=8, L_u=4,
    n_samples=data["n_samples"], n_batches=data["n_batches"],
    n_age_cats=data["n_age_cats"],
    hidden_dim=32, encoder_n_layers=1, emb_dim=8, n_heads=2,
    log_phi_init=math.log(200.0),
    hurdle_bce_weight=1.0, presence_weight=0.5,
    use_mog_prior=USE_MOG, n_mog_components=4,
    prior_type=PRIOR_STR,
)
_h2_init = {k: v for k, v in model_config_h2.items() if k != "prior_type"}
model = h2_mod.MrVI(**_h2_init)
obs_zero = (X == 0).mean(axis=0).clip(0.01, 0.99)
with torch.no_grad():
    model.hurdle_gate.gene_logit.copy_(
        torch.from_numpy(np.log(obs_zero / (1.0 - obs_zero)).astype(np.float32)))
print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

history = h2_mod.train_mrvi(model, dl_full, n_epochs=200, lr=2e-3,
                              kl_warmup_epochs=20, device=device, print_every=20)

model.eval()
with torch.no_grad():
    u_all, z_all        = model.get_latents(X_t, s_t, age_cat_t)
    pi_h_all, p_obs_all = model.get_hurdle_probs(X_t, s_t, b_t, age_cat_t)
    h_all, _            = model.get_dirichlet_mean(X_t, s_t, b_t, age_cat_t)

out = Path("mrvi_hurdle_v2_output"); out.mkdir(exist_ok=True)
def save_df(arr, cols, fname):
    pd.DataFrame(arr, index=idx, columns=cols).reset_index().to_parquet(out / fname, index=False)

save_df(u_all.cpu().numpy(),    [f"u_{i}" for i in range(model.L_u)], "u_latents.parquet")
save_df(z_all.cpu().numpy(),    [f"z_{i}" for i in range(model.L)],   "z_latents.parquet")
save_df(pi_h_all.cpu().numpy(), cols_taxa, "pi_h_dropout.parquet")
save_df(p_obs_all.cpu().numpy(),cols_taxa, "p_obs.parquet")
save_df(h_all.cpu().numpy(),    cols_taxa, "h_dirichlet_mean.parquet")
history.to_csv(out / "training_history.csv", index=False)
data["taxa_info"].to_csv(out / "feature_taxa.csv", index=False)
torch.save({"model_state": model.state_dict(), "config": model_config_h2,
            "n_epochs": 200, "lr": 2e-3, "batch_size": 256}, out / "model.pt")
print(f"Saved → {out}/")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. Hurdle-v3
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("Training Hurdle-v3 …")
print("="*60)

h3_mod = importlib.import_module("mrvi_hurdle_v3")

n_total = len(full_ds)
n_hold  = max(1, int(n_total * 0.15))
train_ds = Subset(full_ds, list(range(n_total - n_hold)))
hold_ds  = Subset(full_ds, list(range(n_total - n_hold, n_total)))
batch_size = min(64, max(8, (n_total - n_hold) // 4))
dl_train_h3  = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
dl_holdout   = DataLoader(hold_ds,  batch_size=len(hold_ds), shuffle=False, num_workers=0)

model_config_h3 = dict(
    G=X.shape[1], L=8, L_u=4,
    n_samples=data["n_samples"], n_batches=data["n_batches"],
    n_age_cats=data["n_age_cats"],
    hidden_dim=32, encoder_n_layers=1, emb_dim=8,
    log_phi_init=math.log(200.0),
    hurdle_bce_weight=1.0, presence_weight=0.5, delta_reg=0.01,
    use_mog_prior=USE_MOG, n_mog_components=4,
    prior_type=PRIOR_STR,
)
_h3_init = {k: v for k, v in model_config_h3.items() if k != "prior_type"}
model = h3_mod.MrVI(**_h3_init)
print(f"Training Hurdle-v3  [{PRIOR_STR} prior] …")
with torch.no_grad():
    model.hurdle_gate.gene_logit.copy_(
        torch.from_numpy(np.log(obs_zero / (1.0 - obs_zero)).astype(np.float32)))
print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

kl_warmup = max(50, data["n_samples"] * 2)
history = h3_mod.train_mrvi(model, dl_train_h3, n_epochs=200, lr=2e-3,
                              kl_warmup_epochs=kl_warmup, device=device, print_every=20,
                              holdout_loader=dl_holdout)

model.eval()
dl_infer = DataLoader(full_ds, batch_size=512, shuffle=False, num_workers=0)
u_list, z_list, pi_list, pobs_list, h_list = [], [], [], [], []
with torch.no_grad():
    for xb, sb, bb, sujb, ageb in dl_infer:
        xb, sb, bb, ageb = xb.to(device), sb.to(device), bb.to(device), ageb.to(device)
        u_b, z_b = model.get_latents(xb, sb, ageb)
        pi_b, po_b = model.get_hurdle_probs(xb, sb, bb, ageb)
        h_b, _ = model.get_dirichlet_mean(xb, sb, bb, ageb)
        u_list.append(u_b.cpu()); z_list.append(z_b.cpu())
        pi_list.append(pi_b.cpu()); pobs_list.append(po_b.cpu()); h_list.append(h_b.cpu())

out = Path("mrvi_hurdle_v3_output"); out.mkdir(exist_ok=True)
def save_df3(arr, cols, fname):
    pd.DataFrame(arr, index=idx, columns=cols).reset_index().to_parquet(out / fname, index=False)

save_df3(torch.cat(u_list).numpy(),    [f"u_{i}" for i in range(model.L_u)], "u_latents.parquet")
save_df3(torch.cat(z_list).numpy(),    [f"z_{i}" for i in range(model.L)],   "z_latents.parquet")
save_df3(torch.cat(pi_list).numpy(),   cols_taxa, "pi_h_dropout.parquet")
save_df3(torch.cat(pobs_list).numpy(), cols_taxa, "p_obs.parquet")
save_df3(torch.cat(h_list).numpy(),    cols_taxa, "h_dirichlet_mean.parquet")
history.to_csv(out / "training_history.csv", index=False)
data["taxa_info"].to_csv(out / "feature_taxa.csv", index=False)
torch.save({"model_state": model.state_dict(), "config": model_config_h3,
            "n_epochs": 200, "lr": 2e-3}, out / "model.pt")
print(f"Saved → {out}/")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. MrVI-LTN
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print(f"Training MrVI-LTN  [{PRIOR_STR} prior] …")
print("="*60)

from mrvi_ltn.train import LTNDataset, train, save_outputs
from mrvi_ltn.model import MrVILTN

logging_mod = importlib.import_module("logging")
logging_mod.basicConfig(level=logging_mod.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

ltn_dataset = LTNDataset("curatedMetagenomicData_output", "metaphlan_tree.nwk",
                          top_n=100, rand_n=0, taxa_universe=tree_universe)
K_ltn   = len(ltn_dataset.taxa)
n_nodes = len(ltn_dataset.node_order)

model = MrVILTN(
    K=K_ltn, n_nodes=n_nodes,
    left_mask=ltn_dataset.left_mask, parent_mask=ltn_dataset.parent_mask,
    L=8, L_u=4,
    n_samples=ltn_dataset.n_samples, n_batches=ltn_dataset.n_batches,
    n_age_cats=ltn_dataset.n_age_cats,
    hidden_dim=32, emb_dim=8, n_heads=2,
    use_mog_prior=USE_MOG, n_mog_components=4,
    decoder_version=1,  # Fixed covariance (v1)
)
# Save prior metadata alongside LTN outputs
_ltn_meta = dict(prior_type=PRIOR_STR, L=8, L_u=4, n_epochs=200, lr=2e-3, decoder_version=1)
print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
print(f"Taxa: {K_ltn}  Nodes: {n_nodes}")

history_ltn = train(model, ltn_dataset, n_epochs=200, lr=2e-3,
                    kl_warmup_epochs=20, batch_size=256, device=device,
                    output_dir="mrvi_ltn_v1_output/", print_every=20)

save_outputs(model, ltn_dataset, device=device, output_dir="mrvi_ltn_v1_output/")
import json
with open("mrvi_ltn_v1_output/train_meta.json", "w") as f:
    json.dump(_ltn_meta, f)
torch.save({
    "model_state": model.cpu().state_dict(),
    "config": dict(
        K=K_ltn, n_nodes=n_nodes, L=8, L_u=4,
        n_samples=ltn_dataset.n_samples, n_batches=ltn_dataset.n_batches,
        n_age_cats=ltn_dataset.n_age_cats,
        hidden_dim=32, emb_dim=8, n_heads=2, ltn_rank=4,
        use_mog_prior=USE_MOG, n_mog_components=4,
        decoder_version=1,
    ),
}, "mrvi_ltn_v1_output/model.pt")
print("Saved → mrvi_ltn_v1_output/")

# ═══════════════════════════════════════════════════════════════════════════════
# 4b. MrVI-LTN (v2: sample-specific covariance, Adam-only)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print(f"Training MrVI-LTN v2  [{PRIOR_STR} prior, Adam-only] …")
print("="*60)

model_v2 = MrVILTN(
    K=K_ltn, n_nodes=n_nodes,
    left_mask=ltn_dataset.left_mask, parent_mask=ltn_dataset.parent_mask,
    L=8, L_u=4,
    n_samples=ltn_dataset.n_samples, n_batches=ltn_dataset.n_batches,
    n_age_cats=ltn_dataset.n_age_cats,
    hidden_dim=32, emb_dim=8, n_heads=2,
    use_mog_prior=USE_MOG, n_mog_components=4,
    decoder_version=2,  # Sample-specific covariance (v2)
)
_ltn_meta_v2 = dict(prior_type=PRIOR_STR, L=8, L_u=4, n_epochs=200, lr=2e-3, decoder_version=2)
print(f"Parameters: {sum(p.numel() for p in model_v2.parameters() if p.requires_grad):,}")

history_ltn_v2 = train(model_v2, ltn_dataset, n_epochs=200, lr=2e-3,
                       kl_warmup_epochs=20, batch_size=256, device=device,
                       output_dir="mrvi_ltn_v2_output/", print_every=20)

save_outputs(model_v2, ltn_dataset, device=device, output_dir="mrvi_ltn_v2_output/")
with open("mrvi_ltn_v2_output/train_meta.json", "w") as f:
    json.dump(_ltn_meta_v2, f)
torch.save({
    "model_state": model_v2.cpu().state_dict(),
    "config": dict(
        K=K_ltn, n_nodes=n_nodes, L=8, L_u=4,
        n_samples=ltn_dataset.n_samples, n_batches=ltn_dataset.n_batches,
        n_age_cats=ltn_dataset.n_age_cats,
        hidden_dim=32, emb_dim=8, n_heads=2, ltn_rank=4,
        use_mog_prior=USE_MOG, n_mog_components=4,
        decoder_version=2,
    ),
}, "mrvi_ltn_v2_output/model.pt")
print("Saved → mrvi_ltn_v2_output/")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. LTN-SGLD  (SGLD DISABLED FOR NOW)
# ═══════════════════════════════════════════════════════════════════════════════
#
# if args.skip_sgld:
#     print("\nSkipping LTN-SGLD (--skip-sgld flag set).")
# else:
#     print("\n" + "="*60)
#     print(f"Training LTN-SGLD  [lr={args.sgld_lr}, T={args.sgld_temp}] …")
#     print("="*60)
#
#     from mrvi_ltn.sgld import train_v2, save_checkpoint_v2
#
#     # Reuse the ltn_dataset already built in step 4
#     model_sgld = MrVILTN(
#         K=K_ltn, n_nodes=n_nodes,
#         left_mask=ltn_dataset.left_mask, parent_mask=ltn_dataset.parent_mask,
#         L=8, L_u=4,
#         n_samples=ltn_dataset.n_samples, n_batches=ltn_dataset.n_batches,
#         n_age_cats=ltn_dataset.n_age_cats,
#         hidden_dim=32, emb_dim=8, n_heads=2, ltn_rank=4,
#         use_mog_prior=USE_MOG, n_mog_components=4,
#         decoder_version=1,  # Fixed covariance (SGLD compatible)
#     )
#     print(f"Parameters: {sum(p.numel() for p in model_sgld.parameters() if p.requires_grad):,}")
#
#     chain = train_v2(
#         model_sgld, ltn_dataset,
#         # Phase 1 — Adam (same as V1)
#         warmup_epochs=200,
#         warmup_lr=2e-3,
#         kl_warmup_epochs=20,
#         # Phase 2 — tighter SGLD
#         sgld_epochs=args.sgld_epochs,
#         sgld_lr=args.sgld_lr,
#         sgld_temperature=args.sgld_temp,
#         sgld_burnin=args.sgld_burnin,
#         sgld_thinning=args.sgld_thin,
#         batch_size=256,
#         device=device,
#         output_dir="mrvi_ltn_sgld_output/",
#         print_every=20,
#     )
#
#     expected = max(0, (args.sgld_epochs - args.sgld_burnin) // args.sgld_thin)
#     print(f"Chain: {len(chain)} decoder samples  (expected ≈ {expected})")
#
#     save_outputs(model_sgld, ltn_dataset,
#                  device=device, output_dir="mrvi_ltn_sgld_output/")
#
#     sgld_cfg = dict(
#         warmup_epochs=200, sgld_epochs=args.sgld_epochs,
#         sgld_lr=args.sgld_lr, sgld_temperature=args.sgld_temp,
#         sgld_burnin=args.sgld_burnin, sgld_thinning=args.sgld_thin,
#         n_chain=len(chain),
#     )
#     ltn_config = dict(
#         K=K_ltn, n_nodes=n_nodes, L=8, L_u=4,
#         n_samples=ltn_dataset.n_samples, n_batches=ltn_dataset.n_batches,
#         n_age_cats=ltn_dataset.n_age_cats,
#         hidden_dim=32, emb_dim=8, n_heads=2, ltn_rank=4,
#         use_mog_prior=USE_MOG, n_mog_components=4,
#         decoder_version=1,
#     )
#     save_checkpoint_v2(model_sgld, chain, ltn_dataset,
#                        config=ltn_config, sgld_cfg=sgld_cfg,
#                        output_dir="mrvi_ltn_sgld_output/")
#
#     import json as _json
#     with open("mrvi_ltn_sgld_output/train_meta.json", "w") as f:
#         _json.dump({**dict(prior_type=PRIOR_STR), **sgld_cfg}, f, indent=2)
#
#     print("Saved → mrvi_ltn_sgld_output/")

print("\nSkipping LTN-SGLD (SGLD disabled for now).")

print("\n" + "="*60)
print("All models retrained successfully.")
print("="*60)
