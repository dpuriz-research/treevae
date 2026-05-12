"""
mrvi_ltn/train.py — Dataset wrapper, training loop, evaluation, and output saving.

Data source: curatedMetagenomicData_output/ (relative_abundance.parquet +
             sample_metadata.parquet) via dataset.load_and_preprocess().
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# Allow importing from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))
from dataset import load_and_preprocess

from .model import MrVILTN
from .tree import load_and_prune_tree, build_transform_matrices, build_balanced_tree, get_tree_taxa

log = logging.getLogger(__name__)


# ── Dataset ───────────────────────────────────────────────────────────────────

class LTNDataset(Dataset):
    """
    Loads curatedMetagenomicData output, intersects selected taxa with the
    pruned phylogenetic tree, re-normalises relative abundances, and exposes
    per-sample tensors for the MrVILTN model.

    Parameters
    ----------
    data_dir  : path to curatedMetagenomicData_output/ directory
    nwk_path  : path to the MetaPhlAn3 Newick tree file
    top_n     : number of most-prevalent taxa passed to load_and_preprocess
    rand_n    : number of random additional taxa passed to load_and_preprocess
    body_site : body-site filter applied in load_and_preprocess
    seed      : RNG seed for random taxon selection

    Attributes
    ----------
    taxa        : list[str]  — final K taxa (after tree pruning)
    node_order  : list[str]  — interior node labels (BFS order, length K-1)
    left_mask   : Tensor (K-1, K)
    parent_mask : Tensor (K-1, K)
    n_samples, n_batches, n_age_cats : embedding vocabulary sizes
    metadata    : DataFrame aligned to dataset rows
    """

    def __init__(
        self,
        data_dir:      str,
        nwk_path:      Optional[str]  = None,
        top_n:         int            = 50,
        rand_n:        int            = 50,
        body_site:     str            = "stool",
        seed:          int            = 42,
        taxa_universe: Optional[list] = None,
    ):
        data_dir = Path(data_dir)

        # ── 1. Load and preprocess abundance from curatedMetagenomicData ──────
        # Restrict taxon selection to tree taxa if universe not supplied externally.
        if taxa_universe is None and nwk_path is not None:
            taxa_universe = get_tree_taxa(nwk_path)
        pp = load_and_preprocess(
            data_dir, top_n=top_n, rand_n=rand_n,
            body_site=body_site, seed=seed,
            taxa_universe=taxa_universe,
        )

        # ── 2. Build tree ─────────────────────────────────────────────────────
        if nwk_path is None:
            tree         = build_balanced_tree(pp["taxa"])
            matched_taxa = pp["taxa"]
        else:
            tree, matched_taxa = load_and_prune_tree(nwk_path, pp["taxa"])
            # With taxa_universe pre-filtering, all selected taxa should match
            if len(matched_taxa) < len(pp["taxa"]):
                log.warning(f"Dropped {len(pp['taxa']) - len(matched_taxa)} taxa "
                            f"not in tree after pre-filtering.")

        # ── 3. Build LTN transform matrices ──────────────────────────────────
        left_mask, parent_mask, node_order = build_transform_matrices(
            tree, matched_taxa
        )

        # ── 4. Filter abundance to matched taxa and re-normalise ──────────────
        abundance_df = pp["abundance"][matched_taxa].copy()
        row_sums = abundance_df.sum(axis=1)
        row_sums = row_sums.where(row_sums > 0, other=1.0)
        abundance_np = abundance_df.div(row_sums, axis=0).values.astype(np.float32)

        # ── 5. Align metadata to (possibly) reindexed abundance rows ─────────
        meta = pp["metadata"].loc[abundance_df.index]

        # ── Store ─────────────────────────────────────────────────────────────
        self.X         = torch.tensor(abundance_np,                dtype=torch.float32)
        self.s_n       = torch.tensor(meta["sample_idx"].values,   dtype=torch.long)
        self.b_n       = torch.tensor(meta["batch_idx"].values,    dtype=torch.long)
        self.subj_n    = torch.tensor(meta["subject_idx"].values,  dtype=torch.long)
        self.age_cat_n = torch.tensor(meta["age_cat_idx"].values,  dtype=torch.long)

        self.taxa        = matched_taxa
        self.node_order  = node_order
        self.left_mask   = left_mask
        self.parent_mask = parent_mask

        self.n_samples  = int(pp["n_samples"])
        self.n_batches  = int(pp["n_batches"])
        self.n_age_cats = int(pp["n_age_cats"])
        self.metadata   = meta

        log.info(
            f"LTNDataset ready: {len(self)} samples, "
            f"{len(matched_taxa)} taxa, {len(node_order)} tree nodes."
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx):
        return (
            self.X[idx],
            self.s_n[idx],
            self.b_n[idx],
            self.subj_n[idx],
            self.age_cat_n[idx],
        )


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    model:             MrVILTN,
    dataset:           LTNDataset,
    n_epochs:          int   = 200,
    lr:                float = 2e-3,
    kl_warmup_epochs:  int   = 20,
    weight_decay:      float = 1e-8,
    batch_size:        int   = 256,
    device:            str   = "cpu",
    output_dir:        str   = "mrvi_ltn_output/",
    print_every:       int   = 10,
) -> pd.DataFrame:
    """
    Train MrVILTN with Adam + cosine LR annealing — matched to mrvi.py.

    Loss = −recon.mean() + kl_weight · (kl_u + zu_penalty)
    where zu_penalty = 0.5 · ‖eps_n‖² (EncoderUZ residual regulariser,
    identical to the term used in MrVI).
    kl_weight ramps linearly from 0 → 1 over kl_warmup_epochs.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model = model.to(device)

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )
    optim = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=n_epochs, eta_min=lr * 0.1
    )

    history = []
    for epoch in range(1, n_epochs + 1):
        kl_weight = min(1.0, epoch / kl_warmup_epochs)
        model.train()
        sum_loss = sum_recon = sum_kl = sum_zu = 0.0
        n_batches_seen = 0

        for batch in loader:
            x_rel, s_n, b_n, subj_n, age_cat = [t.to(device) for t in batch]

            out = model(x_rel, s_n, b_n, subj_n, age_cat)

            recon      = -out["recon"].mean()
            kl_u       = out["kl"].mean()
            zu_penalty = 0.5 * out["eps_n"].pow(2).sum(dim=-1).mean()
            loss       = recon + kl_weight * (kl_u + zu_penalty)

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()

            sum_loss  += loss.item()
            sum_recon += recon.item()
            sum_kl    += kl_u.item()
            sum_zu    += zu_penalty.item()
            n_batches_seen += 1

        scheduler.step()

        row = dict(
            epoch=epoch,
            loss=sum_loss  / n_batches_seen,
            recon=sum_recon / n_batches_seen,
            kl_u=sum_kl   / n_batches_seen,
            zu_penalty=sum_zu / n_batches_seen,
            kl_weight=kl_weight,
        )
        history.append(row)

        if epoch % print_every == 0 or epoch == 1:
            log.info(
                f"Epoch {epoch:4d}/{n_epochs} | "
                f"Loss: {row['loss']:.4f} | Recon: {row['recon']:.4f} | "
                f"KL_u: {row['kl_u']:.4f} | z~u: {row['zu_penalty']:.4f} | "
                f"KLw: {kl_weight:.2f}"
            )

    df = pd.DataFrame(history)
    df.to_csv(Path(output_dir) / "training_history.csv", index=False)
    return df


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model:      MrVILTN,
    dataloader: DataLoader,
    device:     str = "cpu",
) -> dict:
    """Compute mean ELBO, recon, and KL over the given dataloader."""
    model.eval()
    totals = {"elbo": 0.0, "recon": 0.0, "kl": 0.0}
    n = 0
    for batch in dataloader:
        x_rel, s_n, b_n, subj_n, age_cat = [t.to(device) for t in batch]
        out = model(x_rel, s_n, b_n, subj_n, age_cat)
        bs = x_rel.size(0)
        for k in totals:
            totals[k] += out[k].sum().item()
        n += bs
    return {k: v / n for k, v in totals.items()}


# ── Output saving ─────────────────────────────────────────────────────────────

@torch.no_grad()
def save_outputs(
    model:      MrVILTN,
    dataset:    LTNDataset,
    output_dir: str,
    device:     str = "cpu",
    batch_size: int = 512,
):
    """
    Run full-dataset inference and save latents / node parameters.

    Writes to output_dir/:
      z_latents.parquet   — (N, L)        per-sample z_n
      h_latents.parquet   — (N, L)        batch-corrected h_n
      psi_means.parquet   — (N, n_nodes)  μ_ψ(h_n), columns = node labels
      node_order.txt      — interior node labels (BFS order, one per line)
      taxa_used.txt       — K taxa names used after tree pruning (one per line)
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.eval().to(device)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    z_list, h_list, mu_psi_list = [], [], []
    for batch in loader:
        x_rel, s_n, b_n, subj_n, age_cat = [t.to(device) for t in batch]
        out = model(x_rel, s_n, b_n, subj_n, age_cat)
        z_list.append(out["z_n"].cpu().numpy())
        h_list.append(out["h_n"].cpu().numpy())
        mu_psi_list.append(out["mu_psi"].cpu().numpy())

    z_arr      = np.concatenate(z_list,      axis=0)
    h_arr      = np.concatenate(h_list,      axis=0)
    mu_psi_arr = np.concatenate(mu_psi_list, axis=0)

    sample_ids = dataset.metadata.index.tolist()
    L      = z_arr.shape[1]
    out_p  = Path(output_dir)

    pd.DataFrame(
        z_arr, index=sample_ids,
        columns=[f"z_{i}" for i in range(L)],
    ).to_parquet(out_p / "z_latents.parquet")

    pd.DataFrame(
        h_arr, index=sample_ids,
        columns=[f"h_{i}" for i in range(L)],
    ).to_parquet(out_p / "h_latents.parquet")

    pd.DataFrame(
        mu_psi_arr, index=sample_ids,
        columns=dataset.node_order,
    ).to_parquet(out_p / "psi_means.parquet")

    (out_p / "node_order.txt").write_text("\n".join(dataset.node_order))
    (out_p / "taxa_used.txt").write_text("\n".join(dataset.taxa))

    # taxa_info mirrors mrvi_output/feature_taxa.csv for easy comparison
    pd.DataFrame({"taxon": dataset.taxa}).to_csv(
        out_p / "feature_taxa.csv", index=False
    )

    # Save metadata (includes batch_idx, sample_idx) — needed for generation
    dataset.metadata.to_parquet(out_p / "metadata.parquet")

    log.info(f"Outputs saved to {output_dir}")
