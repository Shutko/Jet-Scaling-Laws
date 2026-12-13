#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=spectra
#SBATCH --array=0-9
#SBATCH --time=1:30:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --output=../data/logs/%x-%A_%a.out
# The key's NTK spectra (all N eigenvalues of every sample and half) and both targets' tails on one H100 per task: task
# i of 10 does sample i of every size (about 35 min for the 1e5 pair, 6 for the 3e4 pair, a minute for the rest: the
# reduction 12 min at 1e5, the eigenvectors of the tridiagonal form 11 min in 15 dstemr ranges on 12 threads; host
# memory at most 96 GB = 12 dstemr threads x 8 GB, 66 to 71 GB measured). A sample or half whose spectrum and tail files exist is
# skipped, so the job can be submitted again after a failure. Submit from this folder.
set -euo pipefail
export PYTHONUNBUFFERED=1  # the log fills while the job runs
source rorqual_gpu_env.sh; source key.sh
cd .. && python pipeline.py --steps spectra --part $SLURM_ARRAY_TASK_ID 10 $KEY
