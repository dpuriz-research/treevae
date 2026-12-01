#!/bin/bash
# Rebuild every deck figure from current scores and recompile ONLY the deck (thesis untouched).
#   ./experiments/finish_single_study_slide.sh          # now
#   WAIT=1 sbatch ... experiments/rebuild_deck.sh
# With WAIT=1 it first waits until no covd or c4nodec job is
# queued or running (gen_c4_nodec.py sweep), for at most 8 hours.
set -euo pipefail
ROOT=/scratch/midway3/dpurizhansky/microbiome
PY=/software/python-anaconda-2023.09-el8-x86_64/bin/python
TEX=/software/texlive-2023/bin/x86_64-linux
export LD_LIBRARY_PATH="/software/gcc-12.2.0-el8-x86_64/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$ROOT"

if [[ "${WAIT:-0}" == 1 ]]; then
    deadline=$((SECONDS + 8 * 3600))
    sleep 120   # let the chained score submission register
    while [[ $(squeue -h -u "$USER" -r -n covd,c4nodetr,c4nodesc,c4nodecol,c4nodeagg,c4nodec_chain | wc -l) -gt 0 ]]; do
        (( SECONDS < deadline )) || { echo "timed out waiting for c4nodec jobs" >&2; exit 1; }
        sleep 300
    done
fi

# Same lock as refresh_research_artifacts.sh, so the two never compile at once.
LOCKDIR="$ROOT/outputs/_audit/research_artifacts_refresh.lock.d"
lock_start=$SECONDS
until mkdir "$LOCKDIR" 2>/dev/null; do
    (( SECONDS - lock_start < 5400 )) || { echo "timed out on the artifact lock" >&2; exit 1; }
    sleep 5
done
trap 'rmdir "$LOCKDIR"' EXIT

"$PY" experiments/build_comparison_slides.py
"$PY" experiments/build_single_study_slide.py
"$PY" experiments/build_healthy_single_slide.py
for e in aux out nav snm toc bbl blg; do rm -f "$ROOT/outputs/_audit/thesis_presentation.$e"; done
cp thesis_presentation.tex presentation.tex overleaf_upload/presentation/
cp -r presentation_assets/. overleaf_upload/presentation/presentation_assets/
cd "$ROOT/overleaf_upload/presentation"
# Compile until cross-references settle (frame links and overlay positions need
# several passes after the aux files are cleared), at most six passes.
for pass in 1 2 3 4 5 6; do
    "$TEX/pdflatex" -interaction=nonstopmode -halt-on-error -output-directory="$ROOT/outputs/_audit" \
        thesis_presentation.tex > "$ROOT/logs/presentation_build_current_pass${pass}.log"
    if [[ "$pass" == 1 ]]; then
        (cd "$ROOT/outputs/_audit"; BIBINPUTS="$ROOT/overleaf_upload/presentation:" "$TEX/bibtex" thesis_presentation \
            > "$ROOT/logs/presentation_bibtex_current.log")
    fi
    last="$ROOT/logs/presentation_build_current_pass${pass}.log"
    if (( pass >= 3 )) && ! grep -q "Rerun to get" "$last"; then break; fi
done
cp "$last" "$ROOT/logs/presentation_build_current_pass2.log"
cd "$ROOT"
"$PY" experiments/publish_presentation.py > /dev/null
"$PY" experiments/package_overleaf_projects.py > /dev/null
echo "deck rebuilt; deck at overleaf_upload/presentation/thesis_presentation.pdf"
