#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=features
#SBATCH --array=0-15
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=../data/logs/%x-%A_%a.out
# The key's features and targets, one file per seed file: task i of FEATURES_TASKS does the seed files i, i + FEATURES_TASKS,
# ... (run_key.sh exports FEATURES_TASKS and submits --array=0-<FEATURES_TASKS - 1>; a resubmission of some tasks,
# --array=3,7, keeps each task's seed files). Submit from this folder, after events.sbatch (--dependency=afterok:<its id>).
set -euo pipefail
export PYTHONUNBUFFERED=1  # the log fills while the job runs
: "${KEY:?the job needs KEY in its environment (run_key.sh exports it)}"
source ${CC_CLUSTER}_env.sh; source key.sh
cd .. && python pipeline.py --steps features targets --part $SLURM_ARRAY_TASK_ID ${FEATURES_TASKS:?} $KEY
