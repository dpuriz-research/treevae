#!/bin/bash
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
/software/python-anaconda-2023.09-el8-x86_64/bin/python experiments/summarize_randtree_nodec.py
/software/python-anaconda-2023.09-el8-x86_64/bin/python experiments/render_randtree_nodec.py
