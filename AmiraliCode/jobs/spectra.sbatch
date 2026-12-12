#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=spectra
#SBATCH --time=8:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=../data/logs/%x-%j.out
# The key's NTK spectra (all N eigenvalues of every sample and half) and both targets' tails on one H100: about 20 min
# per 1e5 sample (13 for the eigenvalues, 7 for the thrust powers), 4 per half; the eigenvectors of the tridiagonal
# form take 8 N^2 bytes of host memory (80 GB at N = 1e5). A pair whose spectrum file exists is skipped, so the job can
# be submitted again after a failure. Submit from this folder.
set -euo pipefail
source rorqual_gpu_env.sh; source key.sh
cd .. && python pipeline.py --steps spectra $KEY
