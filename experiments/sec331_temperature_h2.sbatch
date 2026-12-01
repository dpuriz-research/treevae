#!/usr/bin/env bash
#SBATCH --job-name=temp_h2_superseded
#SBATCH --partition=general
#SBATCH --time=00:02:00
#SBATCH --output=temperature_h2_superseded_%j.log
#
# SUPERSEDED 2026-09-22. This used to be one 75-task array over all five
# cohorts. The job is now split so cMD and HMC get their own walltime and
# concurrency, matching sec331_cmd.sbatch / sec331_hmc.sbatch:
#
#   sbatch experiments/sec331_temperature_h2_cmd.sbatch   # 60 cells
#   sbatch experiments/sec331_temperature_h2_hmc.sbatch   # 15 cells
#   sbatch --dependency=afterok:<cmd>:<hmc> \
#          experiments/sec331_temperature_h2_aggregate.sbatch
#
# Submitting this file as well would re-queue all 75 cells alongside the split
# arrays, so it refuses instead of running. ./experiments/sec331_temperature_h2_submit.sh
# submits the correct three jobs and their dependency.
set -euo pipefail
echo "FATAL: superseded. Use sec331_temperature_h2_{cmd,hmc}.sbatch, or" >&2
echo "       ./experiments/sec331_temperature_h2_submit.sh" >&2
exit 1
