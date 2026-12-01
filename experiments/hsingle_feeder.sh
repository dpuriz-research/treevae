#!/bin/bash
# Submit the hsingle training list in chunks, keeping this user's queue under the
# 1,000-job QOS limit. Each chunk is a depth_rerun_train.sbatch array over CFGLIST.
cd /scratch/midway3/dpurizhansky/microbiome
LIST=configs/treevae/hsingle/_todo/all.txt; N=$(wc -l < $LIST); CHUNK=400; off=0
while [ $off -lt $N ]; do
  while [ $(squeue -h -u $USER -r | wc -l) -gt 550 ]; do sleep 60; done
  n=$(( N - off < CHUNK ? N - off : CHUNK ))
  sbatch --account=pi-marlee --partition=caslake --job-name=hsingtr --array=0-$((n-1))%120 \
    --output=logs/hsingle_train_%A_%a.log \
    --export=ALL,CFGDIR=configs/treevae/hsingle/cmd,CFGLIST=$LIST,IDX_OFFSET=$off experiments/depth_rerun_train.sbatch
  off=$((off + n)); sleep 5
done
echo "feeder done: $N configs submitted"
