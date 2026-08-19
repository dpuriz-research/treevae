"""RCC (cluster) job bundling + manual result sync for the dashboard.

The user submits jobs to RCC (UChicago Midway3) **manually** — passwordless
interactive login / 2FA makes one-click SSH submission from the dashboard
unreliable. So this module does two things:

  1. **Bundle** — snapshot a SLURM array (manifest + sbatch) and emit the exact
     copy-paste ``rsync``/``ssh``/``sbatch`` commands to push the repo up and
     submit, into ``outputs/.dashboard_rcc/<ts>/commands.sh``.
  2. **Sync back** — pull a remote ``outputs/`` subdir down with ``rsync``. This
     can run from the dashboard (via ``lib.jobs`` detached, so a long transfer
     survives Streamlit reruns) when the host is reachable, or be copy-pasted;
     either way the caller then clears the run caches so pulled runs appear.

Connection settings (ssh host alias + remote repo path) persist to a small JSON
sidecar so they survive reruns/restarts.
"""
from __future__ import annotations

import json
import shlex
import shutil
from datetime import datetime
from pathlib import Path

from .paths import OUTPUTS_DIR

RCC_DIR = OUTPUTS_DIR / ".dashboard_rcc"
_SETTINGS = RCC_DIR / "settings.json"

DEFAULTS = {
    "host": "",                                   # ssh alias, e.g. "midway3"
    "remote_repo": "~/genai",                     # repo path on RCC
    "out_subdir": "outputs/treevae_hmc_rcc_zoo",  # remote outputs to sync back
}

# repo paths a zoo submission needs on RCC (code + configs + tree asset). Data
# (hmc_data/) is huge and assumed already present on RCC — call it out, don't push it.
PUSH_PATHS = [
    "src/",
    "experiments/",
    "configs/treevae/hmc_rcc_zoo/",
    "assets/hmc_denovo_tree.nwk",
    "requirements.txt",
]


def load_settings() -> dict:
    d = dict(DEFAULTS)
    if _SETTINGS.exists():
        try:
            d.update(json.loads(_SETTINGS.read_text()))
        except Exception:
            pass
    return d


def save_settings(d: dict) -> None:
    RCC_DIR.mkdir(parents=True, exist_ok=True)
    _SETTINGS.write_text(json.dumps({k: d.get(k, DEFAULTS[k]) for k in DEFAULTS}, indent=2))


def _host_prefix(host: str) -> str:
    """'<host>:' for a configured host, or a clear placeholder to fill in."""
    return f"{host}:" if host else "<user@host>:"


# NOTE: remote paths are left BARE (not shlex.quote'd) so a leading '~' expands
# on the REMOTE host. Quoting '~/genai' would make it a literal dir named '~' (or
# expand locally). Local source paths are quoted normally.
def push_cmd(s: dict) -> str:
    repo = s["remote_repo"]
    paths = " ".join(shlex.quote(p) for p in PUSH_PATHS)
    return f"rsync -avR {paths} {_host_prefix(s['host'])}{repo}/"


def submit_cmd(s: dict, sbatch_rel: str) -> str:
    repo = s["remote_repo"]
    # single-quote the whole remote command locally → passed verbatim to the
    # remote shell, which expands '~' itself.
    return f"ssh {s['host'] or '<user@host>'} 'cd {repo} && sbatch {sbatch_rel}'"


def sync_pull_cmd(s: dict) -> str:
    repo, sub = s["remote_repo"], s["out_subdir"]
    return f"rsync -av {_host_prefix(s['host'])}{repo}/{sub}/ {sub}/"


def sync_pull_argv(s: dict) -> list[str]:
    """rsync-down as an argv list for lib.jobs.launch (detached, logged)."""
    repo, sub = s["remote_repo"], s["out_subdir"]
    return ["rsync", "-av", f"{s['host']}:{repo}/{sub}/", f"{sub}/"]


def make_bundle(s: dict, manifest_rel: str, sbatch_rel: str, label: str) -> Path:
    """Snapshot manifest + emit a ready-to-run commands.sh; return the bundle dir."""
    RCC_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    bdir = RCC_DIR / ts
    bdir.mkdir(parents=True, exist_ok=True)

    manifest_src = OUTPUTS_DIR.parent / manifest_rel
    if manifest_src.exists():
        shutil.copy(manifest_src, bdir / "manifest.txt")
        n_cells = len([l for l in manifest_src.read_text().splitlines() if l.strip()])
    else:
        n_cells = 0

    commands = f"""#!/usr/bin/env bash
# RCC submission bundle — {label}
# generated {ts} · {n_cells} array cells · manifest: {manifest_rel}
#
# Settings: host={s['host'] or '(unset)'}  remote_repo={s['remote_repo']}
# hmc_data/ is NOT pushed (large) — ensure it already exists on RCC.
set -euo pipefail

# 1) push code + configs + tree asset up to RCC
{push_cmd(s)}

# 2) submit the SLURM array (build the tree asset on RCC first if you didn't push it)
{submit_cmd(s, sbatch_rel)}

# 3) later, pull results back down (or use the dashboard's "Sync from RCC" button)
{sync_pull_cmd(s)}
"""
    (bdir / "commands.sh").write_text(commands)
    return bdir
