#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=thrust_Zqq
#SBATCH --array=3
#SBATCH --time=0:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=../data/logs/%x-%A_%a.out
set -euo pipefail
source ../rorqual_env.sh
EVENTS=$(printf "../data/events/Zqq_E91.188_as0.1365_run_n100000_seed%d.npz " $(seq 1 25))
python targets.py --events $EVENTS --M $SLURM_ARRAY_TASK_ID --name Zqq_mZ --target thrust
