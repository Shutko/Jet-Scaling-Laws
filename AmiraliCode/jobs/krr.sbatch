#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krr
#SBATCH --time=3:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=../data/logs/%x-%j.out
# The key's KRR draws (KRR_DRAWS in keys.py: 2000 draws at p_max = 1e4, 200 at 1e5, 1e4 test events each) on one H100,
# one set after the other: about 5 and 35 min of GPU at 337 columns, plus the reading of 6e7 rows from /scratch
# (about an hour when /scratch is slow; run_key.sh's --krr-time grows with the columns). Submit from this folder.
set -euo pipefail
export PYTHONUNBUFFERED=1  # the log fills while the job runs
: "${KEY:?the job needs KEY in its environment (run_key.sh exports it)}"
source ${CC_CLUSTER}_gpu_env.sh; source key.sh
cd .. && python pipeline.py --steps krr $KEY
