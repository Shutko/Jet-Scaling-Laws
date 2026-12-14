#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=events
#SBATCH --time=1:30:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --output=../data/logs/%x-%j.out
# The key's events: seed files of 1e5 events, 64 at a time, until the row table is full (about 656 files; 11 batches of
# 1.5 min for Pythia at 91 GeV, longer at higher energies or alpha_s). Submit from this folder. The events go to
# data/events, a link into /scratch. Every sbatch file sources the cluster's environment, <cluster>_env.sh or
# <cluster>_gpu_env.sh (CC_CLUSTER names the cluster on the Alliance's systems).
set -euo pipefail
export PYTHONUNBUFFERED=1  # the log fills while the job runs
: "${KEY:?the job needs KEY in its environment (run_key.sh exports it)}"
source ${CC_CLUSTER}_env.sh; source key.sh
cd .. && python pipeline.py --steps events --workers $SLURM_CPUS_PER_TASK $KEY
