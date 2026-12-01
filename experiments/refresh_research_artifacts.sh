#!/bin/bash
# Rebuild a consistent available-results snapshot; safe for afterany triggers.
set -euo pipefail
trap 'refresh_status=$?; echo "Artifact refresh failed at line $LINENO (exit $refresh_status)" >&2; exit "$refresh_status"' ERR
ROOT=/scratch/midway3/dpurizhansky/microbiome
PY=/software/python-anaconda-2023.09-el8-x86_64/bin/python
TEX=/software/texlive-2023/bin/x86_64-linux
DEST="$ROOT/overleaf_upload/thesis"
BUILD="$ROOT/outputs/_audit/overleaf_build_20261107"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/software/gcc-12.2.0-el8-x86_64/lib64:${LD_LIBRARY_PATH:-}"
mkdir -p "$BUILD" "$ROOT/logs"
LOCKDIR="$ROOT/outputs/_audit/research_artifacts_refresh.lock.d"
lock_start=$SECONDS
until mkdir "$LOCKDIR" 2>/dev/null; do
    if (( SECONDS - lock_start > 5400 )); then
        echo "Timed out awaiting the shared research-artifact lock" >&2
        exit 1
    fi
    sleep 5
done
trap 'rmdir "$LOCKDIR"' EXIT
trap 'exit 143' HUP INT TERM
cd "$ROOT"
if [[ "${1:-}" == --healthy-only ]]; then
    "$PY" experiments/render_healthy_full.py
    "$PY" experiments/build_presentation_figures.py
elif [[ "${1:-}" != --reuse-collected ]]; then
    "$PY" experiments/render_overleaf_new_results.py
    "$PY" experiments/render_overleaf_noz_results.py
    if [[ -f experiments/healthy_full_comparison.tsv ]]; then "$PY" experiments/render_healthy_full.py; fi
    "$PY" experiments/build_presentation_figures.py
    "$PY" experiments/update_research_metadata.py
fi

"$PY" experiments/render_hmc_unconditional.py
"$PY" experiments/render_randtree_nodec.py
if [[ -f experiments/randtree_nodec_runs.tsv ]]; then "$PY" experiments/render_randtree_nodec.py; fi
if [[ -d outputs/hmc_uncond ]]; then "$PY" experiments/render_hmc_unconditional.py; fi
"$PY" experiments/render_full_healthy_factorial.py
if [[ -f experiments/covariance_nodec_runs.tsv ]]; then "$PY" experiments/render_covariance_nodec.py; fi
"$PY" experiments/build_comparison_slides.py
"$PY" experiments/build_single_study_slide.py
"$PY" experiments/apply_document_policy.py

# Compiler caches may have been interrupted; regenerate them from source.
for extension in aux bbl blg out toc lof lot; do
    rm -f "$BUILD/thesis.$extension"
done
for extension in aux out nav snm toc bbl blg; do
    rm -f "$ROOT/outputs/_audit/thesis_presentation.$extension"
done
cd "$DEST"
"$TEX/pdflatex" -interaction=nonstopmode -halt-on-error -output-directory="$BUILD" thesis.tex > "$ROOT/logs/overleaf_dual_richness_pass1_20261107.log"
cd "$BUILD"
BIBINPUTS="$DEST:" "$TEX/bibtex" thesis > "$ROOT/logs/overleaf_bibtex_current.log"
cd "$DEST"
for pass in 2 3; do
    "$TEX/pdflatex" -interaction=nonstopmode -halt-on-error -output-directory="$BUILD" thesis.tex > "$ROOT/logs/overleaf_dual_richness_pass${pass}_20261107.log"
done
/software/xpdf-4.05-el8-x86_64/bin/pdftotext -enc UTF-8 -layout "$BUILD/thesis.pdf" "$BUILD/thesis_text.txt"

cd "$ROOT"
"$PY" - <<'PYFILES'
from pathlib import Path
import shutil
root=Path.cwd();dest=root/'overleaf_upload/presentation'
for name in ['presentation.tex','thesis_presentation.tex']:shutil.copy2(root/name,dest/name)
shutil.copytree(root/'presentation_assets',dest/'presentation_assets',dirs_exist_ok=True)
PYFILES
cd "$ROOT/overleaf_upload/presentation"
for pass in 1 2 3; do
    "$TEX/pdflatex" -interaction=nonstopmode -halt-on-error -output-directory="$ROOT/outputs/_audit" thesis_presentation.tex > "$ROOT/logs/presentation_build_current_pass${pass}.log"
    if [[ "$pass" == 1 ]]; then
        (cd "$ROOT/outputs/_audit"; BIBINPUTS="$ROOT/overleaf_upload/presentation:" "$TEX/bibtex" thesis_presentation > "$ROOT/logs/presentation_bibtex_current.log")
    fi
done
cp "$ROOT/logs/presentation_build_current_pass3.log" "$ROOT/logs/presentation_build_current_pass2.log"
cd "$ROOT"
"$PY" experiments/publish_presentation.py
"$PY" experiments/validate_overleaf_package.py --allow-pending --archive
date -u '+Research artifacts refreshed at %Y-%m-%d %H:%M:%S UTC'
