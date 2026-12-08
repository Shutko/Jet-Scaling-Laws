#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=ntkL4tails_efpV3D20_Zqq_mZ_M3
#SBATCH --array=0-9
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --output=../data/logs/%x-%A_%a.out
set -euo pipefail
source ../rorqual_env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK FLEXIBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
python NTK_spectrum.py --features ../data/features/efpV3D20/Zqq_mZ_M3.npy --N 1000 3000 10000 80000 --s $SLURM_ARRAY_TASK_ID \
    --vectors --targets ../data/targets/thrust/Zqq_mZ_M3.npy
