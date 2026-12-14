#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=cov
#SBATCH --time=0:20:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=../data/logs/%x-%j.out
# The key's covariance spectra (GaussianAndCov/cov_spectrum.py: the 337 eigenvalues of each NTK sample's first 40,000
# standardized events) on CPU cores: a few minutes, most of it reading the rows. Submit from this folder.
set -euo pipefail
export PYTHONUNBUFFERED=1  # the log fills while the job runs
: "${KEY:?the job needs KEY in its environment (run_key.sh exports it)}"
source ${CC_CLUSTER}_env.sh; source key.sh
cd .. && python pipeline.py --steps cov $KEY
