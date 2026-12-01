#!/bin/bash
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
refresh_source=$(cat experiments/refresh_research_artifacts.sh)
exec /bin/bash -c "$refresh_source" -- --reuse-collected
