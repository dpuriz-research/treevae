#!/bin/bash
# Read the maintained script at execution time rather than spool an old copy.
refresh_source=$(cat /scratch/midway3/dpurizhansky/microbiome/experiments/refresh_research_artifacts.sh)
exec /bin/bash -c "$refresh_source" -- "$@"
