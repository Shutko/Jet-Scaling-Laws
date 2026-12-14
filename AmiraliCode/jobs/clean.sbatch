#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=clean
#SBATCH --time=0:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=../data/logs/%x-%j.out
# Deletes the key's features (pipeline.py's clean step), the large per-seed files, once its spectra, tails and KRR
# files are all there; the last job of a key's chain (run_key.sh), after its spectra and krr jobs
# (--dependency=afterok:<spectra id>:<krr id>). Submit from this folder.
set -euo pipefail
: "${KEY:?the job needs KEY in its environment (run_key.sh exports it)}"
source ${CC_CLUSTER}_env.sh; source key.sh
cd .. && python pipeline.py --steps clean $KEY
