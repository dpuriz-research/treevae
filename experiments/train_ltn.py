"""train_ltn.py — Train MrVI-LTN only."""

import argparse, importlib, json, logging
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

parser = argparse.ArgumentParser()
parser.add_argument("--prior", choices=["gaussian", "mog"], default="gaussian")
parser.add_argument("--decoder", type=int, choices=[1, 2], default=1,
                    help="Decoder version: 1=fixed covariance (use with SGLD), 2=sample-specific (Adam only)")
args = parser.parse_args()

USE_MOG   = args.prior == "mog"
PRIOR_STR = "MoG" if USE_MOG else "Isotropic Gaussian"

device = ("mps"  if torch.backends.mps.is_available() else
          "cuda" if torch.cuda.is_available()          else "cpu")
print(f"Prior: {PRIOR_STR}  |  Device: {device}")

from mrvi_ltn.train import LTNDataset, train, save_outputs
from mrvi_ltn.model import MrVILTN

dataset = LTNDataset("curatedMetagenomicData_output", nwk_path="metaphlan_tree.nwk",
                     top_n=100, rand_n=0)
K       = len(dataset.taxa)
n_nodes = len(dataset.node_order)

model = MrVILTN(
    K=K, n_nodes=n_nodes,
    left_mask=dataset.left_mask, parent_mask=dataset.parent_mask,
    L=8, L_u=4,
    n_samples=dataset.n_samples, n_batches=dataset.n_batches,
    n_age_cats=dataset.n_age_cats,
    hidden_dim=32, emb_dim=8, n_heads=2,
    use_mog_prior=USE_MOG, n_mog_components=4,
    decoder_version=args.decoder,
)
print(f"Taxa: {K}  Nodes: {n_nodes}  "
      f"Params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

train(model, dataset, n_epochs=200, lr=2e-3,
      kl_warmup_epochs=20, batch_size=256, device=device,
      output_dir="mrvi_ltn_output/", print_every=20)

save_outputs(model, dataset, device=device, output_dir="mrvi_ltn_output/")

meta = dict(prior_type=PRIOR_STR, L=8, L_u=4, n_epochs=200, lr=2e-3,
            decoder_version=args.decoder)
with open("mrvi_ltn_output/train_meta.json", "w") as f:
    json.dump(meta, f)

# Save model checkpoint for downstream generation
torch.save({
    "model_state": model.cpu().state_dict(),
    "config": dict(
        K=K, n_nodes=n_nodes, L=8, L_u=4,
        n_samples=dataset.n_samples, n_batches=dataset.n_batches,
        n_age_cats=dataset.n_age_cats,
        hidden_dim=32, emb_dim=8, n_heads=2,
        ltn_rank=4,
        use_mog_prior=USE_MOG, n_mog_components=4,
        decoder_version=args.decoder,
    ),
}, "mrvi_ltn_output/model.pt")

print("Saved → mrvi_ltn_output/")
