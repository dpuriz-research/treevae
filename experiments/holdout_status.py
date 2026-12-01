#!/usr/bin/env python
"""Did the held-out replicates train properly? Read-only; run it on DSI.

For every run in experiments/holdout_runs.tsv it decides one status --

    trained       best_model.pt exists (then checked, below)
    running       its SLURM task is running right now
    failed        the task log ends in a Python traceback / FATAL
    timeout       SLURM killed it at the walltime limit
    oom           SLURM killed it for memory
    cancelled     scancel'd
    died          the log stops with no error and the task is no longer
                  queued (node failure, preemption)
    not started   no log yet: still queued, or not yet submitted

-- and for every TRAINED run checks that it trained the way it claims to:

    corrupt_ckpt     best_model.pt is empty, or (--deep) cannot be loaded: a save
                     cut short, e.g. by the 2026-10-24 full quota. Delete the run
                     dir and resubmit; it is retrained.
    no_split         holdout_split.json missing (the run did not hold out)
    split_mismatch   its test_frac / split seed / train_seed differ from the config
    nan_loss         a non-finite validation loss in training_history.csv
    best_at_start    best validation epoch <= 2: stopped learning immediately
    val_vs_source    best val loss / the source run's is outside [0.67, 1.5]:
                     the two score per-sample losses on the same cohort, so a
                     sound replicate sits near 1 (a little above: 60% vs 85%
                     of the rows)
Plus, as information rather than a fault: hit_epoch_cap (never early-stopped;
normal for HMC, whose source runs mostly ran their 150 epochs too).

    ./experiments/py.sh experiments/holdout_status.py               # summary
    ./experiments/py.sh experiments/holdout_status.py --list failed,timeout,oom,died
    ./experiments/py.sh experiments/holdout_status.py --list suspect
    ./experiments/py.sh experiments/holdout_status.py --deep        # + open every checkpoint

--deep also loads each best_model.pt and checks it carries the holdout split
(the thing the scorers verify); slower, so not the default. A per-run table is
written to outputs/holdout/_status/holdout_status.tsv. Logs are read from the
repo root, where holdout_submit.sh submits the arrays.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOG_RE = re.compile(r"^holdout_train_(cmd|hmc)_(\d+)_(\d+)\.log$")
TASK_RE = re.compile(r"^task \d+/\d+\s+config (\S+)", re.M)
ERR_RE = re.compile(r"^\s*([A-Za-z_][\w.]*(?:Error|Exception|Exit|Mismatch)\b.*)$", re.M)
FAULTS = ("failed", "timeout", "oom", "cancelled", "died", "finished_no_ckpt")
FLAGS = ("corrupt_ckpt", "no_split", "split_mismatch", "nan_loss", "best_at_start",
         "val_vs_source")
STATUS_ORDER = ["trained", "running", "not started", *FAULTS]


def parse_log(path: Path) -> dict | None:
    m = LOG_RE.match(path.name)
    text = path.read_text(errors="replace")
    name = TASK_RE.search(text)
    if m is None or name is None:
        return None
    out = {"name": name.group(1), "kind": m.group(1), "job": int(m.group(2)),
           "task": int(m.group(3)), "mtime": path.stat().st_mtime, "log": path.name,
           "error": ""}
    if "ALREADY TRAINED" in text:
        out["outcome"] = "skipped"
    elif "DUE TO TIME LIMIT" in text:
        out["outcome"] = "timeout"
    elif re.search(r"oom[-_ ]kill|out of memory", text, re.I):
        out["outcome"] = "oom"
    elif "CANCELLED AT" in text:
        out["outcome"] = "cancelled"
    elif "Traceback (most recent call last)" in text or "FATAL" in text:
        out["outcome"] = "failed"
        errs = ERR_RE.findall(text) or [l for l in text.splitlines() if "FATAL" in l]
        out["error"] = (errs[-1] if errs else "").strip()[:160]
    elif re.search(r"^task \d+ \(\S+\) finished", text, re.M):
        out["outcome"] = "finished"
    else:
        out["outcome"] = "started"
    return out


def squeue_tasks() -> tuple[set, dict] | None:
    """({(kind, array_job, task)} running, {kind: n pending}), or None."""
    try:
        res = subprocess.run(
            ["squeue", "-h", "-u", os.environ.get("USER", ""), "-r",
             "-n", "holdcmd,holdhmc", "-o", "%j|%F|%K|%T"],
            capture_output=True, text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    running, pending = set(), {"cmd": 0, "hmc": 0}
    for line in res.stdout.splitlines():
        try:
            name, job, task, state = line.strip().split("|")
            kind = name.replace("hold", "")
            if state == "RUNNING":
                running.add((kind, int(job), int(task)))
            elif state == "PENDING":
                pending[kind] = pending.get(kind, 0) + 1
        except ValueError:
            continue
    return running, pending


def best_val(path: Path):
    """(n_epochs, best_epoch, best_val, all_finite) from a training_history.csv."""
    h = pd.read_csv(path, usecols=["epoch", "val_loss"])
    v = h["val_loss"].to_numpy(dtype=float)
    finite = bool(np.isfinite(v).all())
    if not np.isfinite(v).any():
        return len(h), None, float("nan"), finite
    i = int(np.nanargmin(v))
    return len(h), int(h["epoch"].iloc[i]), float(v[i]), finite


def check_trained(run: Path, cfg: dict, source: Path, deep: bool) -> dict:
    out = {"flags": [], "info": []}
    if (run / "best_model.pt").stat().st_size == 0:
        out["flags"].append("corrupt_ckpt")
    split = run / "holdout_split.json"
    if not split.exists():
        out["flags"].append("no_split")
    else:
        sp = json.loads(split.read_text())
        want = cfg.get("holdout", {})
        if (abs(sp.get("test_frac", -1) - want.get("test_frac", -2)) > 1e-12
                or sp.get("seed") != want.get("seed")
                or sp.get("train_seed") != cfg.get("train_seed")):
            out["flags"].append("split_mismatch")
        out["n_test"] = sp.get("n_test")
        out["min_test_per_batch"] = min(sp.get("n_test_per_batch") or [0])
    hist = run / "training_history.csv"
    if hist.exists():
        n_ep, best_ep, best, finite = best_val(hist)
        out.update(epochs=n_ep, best_epoch=best_ep, best_val=best)
        if not finite:
            out["flags"].append("nan_loss")
        if best_ep is not None and best_ep <= 2:
            out["flags"].append("best_at_start")
        if n_ep >= int(cfg.get("epochs", 10 ** 9)):
            out["info"].append("hit_epoch_cap")
        src = source / "training_history.csv"
        if src.exists() and np.isfinite(best):
            _, _, src_best, _ = best_val(src)
            if np.isfinite(src_best) and src_best != 0:
                ratio = best / src_best
                out["val_ratio"] = ratio
                if not 0.67 <= ratio <= 1.5:
                    out["flags"].append("val_vs_source")
    else:
        out["flags"].append("nan_loss")          # no history at all: treat as broken
    if deep and "corrupt_ckpt" not in out["flags"]:
        import torch
        try:
            ck = torch.load(run / "best_model.pt", map_location="cpu", weights_only=False)
        except Exception:                        # truncated / unreadable
            out["flags"].append("corrupt_ckpt")
            return out
        hold = ck.get("holdout")
        if hold is None or hold.get("seed") != cfg["holdout"]["seed"] or (
                out.get("n_test") is not None and hold.get("n_test") != out["n_test"]):
            out["flags"].append("split_mismatch")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="experiments/holdout_runs.tsv")
    ap.add_argument("--logs-dir", default=".", help="where the SLURM task logs are")
    ap.add_argument("--out", default="outputs/holdout/_status/holdout_status.tsv")
    ap.add_argument("--list", default="",
                    help="print the configs with these statuses/flags, comma-separated "
                         "(e.g. failed,timeout,oom,died or suspect)")
    ap.add_argument("--deep", action="store_true",
                    help="also open every checkpoint and check its holdout split")
    args = ap.parse_args()

    man = pd.read_csv(ROOT / args.manifest, sep="\t", comment="#", dtype=str,
                      keep_default_na=False)
    logs: dict[str, dict] = {}
    for p in (ROOT / args.logs_dir).glob("holdout_train_*_*_*.log"):
        rec = parse_log(p)
        if rec is None or rec["outcome"] == "skipped":
            continue
        if rec["name"] not in logs or rec["mtime"] > logs[rec["name"]]["mtime"]:
            logs[rec["name"]] = rec
    sq = squeue_tasks()
    running = sq[0] if sq else set()

    rows = []
    for r in man.itertuples():
        cfg_path = ROOT / r.config
        cfg = json.loads(cfg_path.read_text())
        name = cfg_path.stem
        run = ROOT / r.run_dir
        parts = Path(r.source_run_dir).parts
        row = {"config": r.config, "run_dir": r.run_dir, "seed": int(r.seed),
               "loader": cfg_path.parent.name, "root": parts[1], "cohort": parts[2],
               "tags": r.tags, "log": "", "error": ""}
        log = logs.get(name)
        if log:
            row["log"], row["error"] = log["log"], log["error"]
        if (run / "best_model.pt").exists():
            row["status"] = "trained"
            row["mtime"] = (run / "best_model.pt").stat().st_mtime
            row.update(check_trained(run, cfg, ROOT / r.source_run_dir, args.deep))
        elif log is None:
            row["status"] = "not started"
        elif log["outcome"] in ("timeout", "oom", "cancelled", "failed"):
            row["status"] = log["outcome"]
        elif log["outcome"] == "finished":
            row["status"] = "finished_no_ckpt"      # ran to the end, never improved
        elif sq is None or (log["kind"], log["job"], log["task"]) in running:
            row["status"] = "running"               # (no squeue: assume so)
        else:
            row["status"] = "died"
        row["flags"] = ",".join(row.get("flags", []))
        row["info"] = ",".join(row.get("info", []))
        rows.append(row)
    df = pd.DataFrame(rows)

    # ── summary ──────────────────────────────────────────────────────────────
    pd.set_option("display.width", 200)
    cols = [s for s in STATUS_ORDER if s in set(df["status"])]
    tab = pd.crosstab([df["seed"], df["loader"]], df["status"]).reindex(columns=cols, fill_value=0)
    tab["total"] = tab.sum(axis=1)
    print(f"held-out training status ({len(df)} runs)\n")
    print(tab.to_string(), "\n")
    by_root = pd.crosstab(df["root"], df["status"]).reindex(columns=cols, fill_value=0)
    by_root["total"] = by_root.sum(axis=1)
    print(by_root.to_string(), "\n")
    if sq is not None:
        print(f"queue: {len(running)} running, pending {sq[1]}")
    else:
        print("queue: squeue unavailable -- log-only statuses ('running' may be 'died')")

    tr = df[df["status"] == "trained"]
    if len(tr):
        flags = pd.Series([f for s in tr["flags"] if s for f in s.split(",")]).value_counts()
        print(f"\ntrained runs: {len(tr)}; with a problem flag: {(tr['flags'] != '').sum()}")
        for f in FLAGS:
            if f in flags:
                print(f"  {f:<15} {flags[f]}")
        if "val_ratio" in tr and tr["val_ratio"].notna().any():
            q = tr["val_ratio"].quantile([0.05, 0.5, 0.95])
            print(f"  best val loss / source run's: median {q[0.5]:.3f} "
                  f"(5-95%: {q[0.05]:.3f}-{q[0.95]:.3f})")
        cap = tr["info"].str.contains("hit_epoch_cap")
        print(f"  hit the epoch cap (info only): {int(cap.sum())} "
              f"({int((cap & (tr['loader'] == 'hmc')).sum())} HMC)")
        if "min_test_per_batch" in tr:
            print(f"  smallest per-study test set: {int(tr['min_test_per_batch'].min())} rows")
        # completion rate over the last 6h, per loader, for an ETA
        now, win = time.time(), 6 * 3600
        for loader in ("cmd", "hmc"):
            sub = df[df["loader"] == loader]
            done = (sub["status"] == "trained").sum()
            recent = (sub.get("mtime", pd.Series(dtype=float)) > now - win).sum()
            left = len(sub) - done
            eta = f", ~{left / (recent / 6):.0f} h to go at the last 6 h's rate" if recent and left else ""
            print(f"  {loader}: {done}/{len(sub)} trained, {recent} in the last 6 h{eta}")

    bad = df[df["status"].isin(FAULTS)]
    if len(bad):
        print(f"\nproblems: {len(bad)} runs")
        print(bad["status"].value_counts().to_string())
        errs = bad.loc[bad["error"] != "", "error"].value_counts().head(8)
        if len(errs):
            print("\nmost common errors:")
            for e, n in errs.items():
                print(f"  {n:>4}  {e}")
        print("\nlist them:  ./experiments/py.sh experiments/holdout_status.py "
              "--list failed,timeout,oom,died")
    if len(tr) and tr["flags"].str.contains("corrupt_ckpt").any():
        print("\ncorrupt checkpoints: delete those run dirs, then resubmit `train` -- "
              "a cell without best_model.pt is retrained:\n  ./experiments/py.sh "
              "experiments/holdout_status.py --deep --list corrupt_ckpt")
    if not len(bad) and len(tr) and not (tr["flags"] != "").any():
        print("\nno failures and no flagged runs so far")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["mtime"], errors="ignore").to_csv(out, sep="\t", index=False)
    print(f"\nper-run table: {args.out}")

    if args.list:
        want = {w.strip() for w in args.list.split(",") if w.strip()}
        flagged = df["flags"].fillna("") != ""
        sel = df["status"].isin(want) | df["flags"].fillna("").apply(
            lambda s: bool(want & set(s.split(","))))
        if "suspect" in want:
            sel |= flagged
        print(f"\n{int(sel.sum())} runs matching {sorted(want)}:")
        for r in df[sel].itertuples():
            extra = r.error or r.flags
            print(f"  {r.status:<12} {r.config}" + (f"   [{r.log}] {extra}" if extra or r.log else ""))


if __name__ == "__main__":
    main()
