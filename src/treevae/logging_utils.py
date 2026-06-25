"""Shared logging for TreeRatioVAE train / inference / eval scripts.

`setup_logging(name)` gives every script a consistent, timestamped log that goes
to BOTH the console and `logs/<name>_<timestamp>.log`.  It also tees raw stdout/
stderr to the same file, so existing `print()` output (e.g. the dataset summary
from data.py / dataset.py, library `logging`) is captured without rewriting it.

Typical use at the top of a script's main():

    from treevae.logging_utils import setup_logging, log_context
    log, logfile = setup_logging("train_treevae")
    log_context(log, config=cfg, args=vars(args))
    ...
    log.info("done")
"""
from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent     # repo root


class _Tee:
    """Write to several streams at once (used to mirror stdout/stderr to a file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def setup_logging(name: str, log_dir: str | Path = None, level=logging.INFO,
                  capture_stdout: bool = True):
    """Configure root logging to console + a timestamped file; return (logger, path).

    name           : log-file prefix (usually the script name).
    log_dir        : directory for the log file (default <repo>/logs).
    capture_stdout : also tee print()/stderr into the same file.
    """
    log_dir = Path(log_dir) if log_dir else _ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logfile = log_dir / f"{name}_{ts}.log"

    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s",
                            "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):                          # idempotent re-config
        root.removeHandler(h)

    fh = logging.FileHandler(logfile)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.__stdout__)             # real console (not tee)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)

    if capture_stdout:
        # print() → console + file; logging StreamHandler already targets real
        # stdout, so records are not double-written through the tee.
        tee_fh = open(logfile, "a")
        sys.stdout = _Tee(sys.__stdout__, tee_fh)
        sys.stderr = _Tee(sys.__stderr__, tee_fh)

    log = logging.getLogger(name)
    log.info(f"=== {name} === logging to {logfile}")
    return log, logfile


def log_context(log: logging.Logger, config: dict = None, args: dict = None):
    """Log environment, git state, config and args — the reproducibility header."""
    try:
        import torch
        tver = torch.__version__
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        tver, dev = "n/a", "n/a"
    log.info(f"python {sys.version.split()[0]}  torch {tver}  device {dev}  "
             f"{platform.platform()}")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=_ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=_ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
        log.info(f"git {commit}{' (dirty tree)' if dirty else ''}")
    except Exception:
        pass
    if config is not None:
        log.info("config: " + json.dumps({k: v for k, v in config.items()
                                          if not k.startswith("_comment")},
                                         default=str))
    if args is not None:
        log.info("args: " + json.dumps(args, default=str))


def stamp_fig(fig, fontsize: int = 6):
    """Add a small 'generated: <timestamp>' caption to a figure's bottom-right
    corner, so any saved PNG records when it was produced (not just the run's
    timestamped log file). Call right before fig.savefig(...).
    """
    fig.text(0.995, 0.005, f"generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
             ha="right", va="bottom", fontsize=fontsize, color="#888888")
    return fig


def stamp_df(df):
    """Return a copy of df with a constant 'generated_at' column, so any saved
    CSV records when it was produced. Call right before df.to_csv(...).
    """
    df = df.copy()
    df["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return df


class Timer:
    """Context manager that logs the wall-time of a block.

        with Timer(log, "generation"):
            ...
    """

    def __init__(self, log: logging.Logger, label: str):
        self.log = log
        self.label = label

    def __enter__(self):
        self.t0 = time.time()
        self.log.info(f"{self.label} …")
        return self

    def __exit__(self, *exc):
        dt = time.time() - self.t0
        if exc[0] is None:
            self.log.info(f"{self.label} done ({dt:.1f}s)")
        else:
            self.log.error(f"{self.label} FAILED after {dt:.1f}s: {exc[1]}")
        return False
