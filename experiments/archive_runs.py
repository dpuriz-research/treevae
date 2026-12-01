#!/usr/bin/env python
"""
archive_runs.py — move superseded runs out of outputs/gold/ into outputs_archive/,
recording WHY each one went, with a manifest that makes the move reversible.

    python experiments/archive_runs.py --plan       # show what would move
    python experiments/archive_runs.py --apply      # do it
    python experiments/archive_runs.py --restore    # put everything back

WHAT IS ARCHIVED, AND THE EVIDENCE FOR IT

  sweep_arch (48 runs, combined4) -- NULL RESULT, settled.
      All six uz_type conditioners land within 0.00037-0.00050 median h^2: a
      1.35x spread at the 1e-4 level on a SINGLE seed, i.e. no detectable
      difference. The sweep answered its question ("does the conditioning
      architecture matter?" -> no), and 48 live runs is a lot to keep for a null.
      NOTE the corollary: it is NOT evidence that xattn1 is best. It ranked last.

  sweep_niid (48 runs, 3 cohorts) -- ANSWERED.
      iid (0.00043) and mixed (0.00051) are indistinguishable; moe is ~20x worse
      (0.00869). The finding is recorded; the runs themselves are redundant with
      the core matrix, which already uses one sample_mode per cohort.

WHAT STAYS LIVE

  The core matrix (cohort x model x loss_mode). That is the comparison the
  headline result rests on -- conjugate DM/DTM beating LTN/LN by ~70x in pooled
  median h^2 -- and the losing families are the EVIDENCE for it, not clutter.
  Archiving them would make the finding unreproducible from what remains.

Archiving here means MOVING, never deleting: everything lands in
outputs_archive/gold_<set>/ (gitignored, same disk) and --restore puts it back.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "outputs" / "gold"
ARCHIVE = ROOT / "outputs_archive"
MANIFEST = ARCHIVE / "gold_archive_manifest.json"

RULES = [
    ("_arch_", "gold_sweep_arch",
     "uz_type sweep: NULL result (all 6 conditioners within 0.00037-0.00050 "
     "median h^2, 1.35x spread at 1e-4 on one seed = no detectable difference)"),
    ("_niid_", "gold_sweep_niid",
     "sample_mode sweep: ANSWERED (iid 0.00043 ~ mixed 0.00051; moe 0.00869, "
     "~20x worse). Core matrix already fixes one sample_mode per cohort."),
]


def classify(run: Path):
    for token, dest, reason in RULES:
        if token in run.name:
            return dest, reason
    return None, None


def h2_of(run: Path):
    mj = run / "metrics.json"
    if not mj.exists():
        return None
    try:
        return json.loads(mj.read_text()).get("rdr_hellinger2_equal_batch")
    except Exception:
        return None


def plan():
    moves = []
    for run in sorted(GOLD.glob("*/*")):
        if not run.is_dir():
            continue
        dest, reason = classify(run)
        if dest:
            moves.append(dict(run=str(run.relative_to(ROOT)), cohort=run.parent.name,
                              dest=dest, reason=reason, h2=h2_of(run)))
    return moves


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--apply", action="store_true")
    g.add_argument("--restore", action="store_true")
    args = ap.parse_args()

    if args.restore:
        if not MANIFEST.exists():
            print(f"No manifest at {MANIFEST} — nothing to restore."); return 1
        man = json.loads(MANIFEST.read_text())
        n = 0
        for m in man["moved"]:
            src = ROOT / m["archived_to"]
            dst = ROOT / m["run"]
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst)); n += 1
        print(f"restored {n} run(s) to outputs/gold/")
        MANIFEST.unlink()
        return 0

    moves = plan()
    if not moves:
        print("Nothing matches the archive rules — outputs/gold/ is already lean.")
        return 0

    by_dest = {}
    for m in moves:
        by_dest.setdefault(m["dest"], []).append(m)
    live_before = sum(1 for _ in GOLD.glob("*/*"))
    print(f"{len(moves)} run(s) to archive  (of {live_before} live)\n")
    for dest, items in by_dest.items():
        print(f"  -> outputs_archive/{dest}/   [{len(items)} runs]")
        print(f"     reason: {items[0]['reason']}")
        hs = [i["h2"] for i in items if i["h2"] is not None]
        if hs:
            print(f"     h^2 range: {min(hs):.5f} - {max(hs):.5f}")
        print()

    if args.plan:
        print("(dry run — pass --apply to move, --restore to undo afterwards)")
        return 0

    moved = []
    for m in moves:
        src = ROOT / m["run"]
        dst = ARCHIVE / m["dest"] / m["cohort"] / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            print(f"  skip (exists): {dst.relative_to(ROOT)}"); continue
        shutil.move(str(src), str(dst))
        moved.append(dict(m, archived_to=str(dst.relative_to(ROOT))))
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(
        {"moved": moved,
         "note": "Reversible: python experiments/archive_runs.py --restore"},
        indent=2) + "\n")
    live_after = sum(1 for _ in GOLD.glob("*/*"))
    print(f"moved {len(moved)} run(s).  outputs/gold: {live_before} -> {live_after}")
    print(f"manifest: {MANIFEST.relative_to(ROOT)}")
    print("undo with:  python experiments/archive_runs.py --restore")
    return 0


if __name__ == "__main__":
    sys.exit(main())
