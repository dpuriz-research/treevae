#!/bin/bash
set -euo pipefail
ROOT=/scratch/midway3/dpurizhansky/microbiome
cd "$ROOT"
MANIFEST="$ROOT/experiments/research_refresh_jobs.tsv"
if [[ -s "$MANIFEST" ]]; then
    cat "$MANIFEST"
    exit 0
fi
printf 'trigger_scoring_jobs\trefresh_job_id\n' > "$MANIFEST"
for parent in 62581116 62581120 62581121 62581122 62581167 62581168; do
    result=$(sbatch --parsable --account=pi-marlee --partition=caslake \
        --cpus-per-task=1 --mem=16G --time=02:00:00 --job-name=thesis_refresh \
        --dependency="afterany:$parent" --chdir="$ROOT" \
        --output='logs/artifacts_refresh_%j.log' --export=ALL \
        experiments/research_refresh.sbatch)
    printf '%s\t%s\n' "$parent" "${result%%;*}" >> "$MANIFEST"
done
parents=62581116:62581120:62581121:62581122:62581167:62581168
result=$(sbatch --parsable --account=pi-marlee --partition=caslake \
    --cpus-per-task=1 --mem=16G --time=02:00:00 --job-name=thesis_final \
    --dependency="afterany:$parents" --chdir="$ROOT" \
    --output='logs/artifacts_refresh_%j.log' --export=ALL \
    experiments/research_refresh.sbatch)
printf '%s\t%s\n' "$parents" "${result%%;*}" >> "$MANIFEST"
cp "$MANIFEST" "$ROOT/outputs/thesis_supplements/data/research_refresh_jobs.tsv"
cat "$MANIFEST"
