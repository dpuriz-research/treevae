#!/bin/bash
#SBATCH --job-name=ltnsource-setup
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/ltn_source_setup_%j.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export LD_LIBRARY_PATH=/software/openblas-0.3.29-el8-x86_64/lib:/software/gcc-10.2.0-el8-x86_64/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export R_LIBS_USER="$PWD/outputs/ltn_source_reproduction_20261110/Rlib"
export R_MAKEVARS_USER="$PWD/outputs/ltn_source_reproduction_20261110/_audit/Makevars"
export MAKEFLAGS=-j2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$R_LIBS_USER"
R=/software/R-4.4.1-el8-x86_64/bin/R
"$R" CMD INSTALL -l "$R_LIBS_USER" outputs/ltn_source_reproduction_20261110/upstream/BayesLogit_2.1.tar.gz
"$R" CMD INSTALL -l "$R_LIBS_USER" outputs/ltn_source_reproduction_20261110/upstream/data.tree_1.2.0.tar.gz
/software/R-4.4.1-el8-x86_64/bin/Rscript -e 'library(BayesLogit);library(data.tree);library(ape);library(statmod);library(mvtnorm);sessionInfo()'
