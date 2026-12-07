#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=gen_Zqq
#SBATCH --array=1-25
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=../data/logs/%x-%A_%a.out
set -euo pipefail
source ../rorqual_env.sh
python gen_Zqq.py -n 100000 --seed $SLURM_ARRAY_TASK_ID
