#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=efpV3D20_Zqq
#SBATCH --array=3
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=../data/logs/%x-%A_%a.out
set -euo pipefail
source ../rorqual_env.sh
EVENTS=$(printf "../data/events/Zqq_E91.188_as0.1365_run_n100000_seed%d.npz " $(seq 1 25))
python EFP_3vertex_features_generation.py --events $EVENTS --M $SLURM_ARRAY_TASK_ID --name Zqq_mZ
