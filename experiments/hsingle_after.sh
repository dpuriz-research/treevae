#!/bin/bash
# After every hsingle training chunk: score (prior + posterior), then rebuild the deck.
cd /scratch/midway3/dpurizhansky/microbiome
until grep -q "feeder done" logs/hsingle_feeder.log && [ $(squeue -h -u $USER -n hsingtr | wc -l) -eq 0 ]; do sleep 120; done
sc=$(sbatch --parsable --account=pi-marlee --array=0-99 --export=ALL,N_TASKS=100,MANIFEST=experiments/covd_hsingle_runs.tsv experiments/covd.sbatch)
echo "scoring $sc"
db=$(sbatch --parsable --account=pi-marlee --partition=caslake --job-name=deckbuild --time=01:00:00 --mem=4G \
     --dependency=afterany:$sc --output=logs/deckbuild_%j.log experiments/rebuild_deck.sh)
echo "deck rebuild $db"
