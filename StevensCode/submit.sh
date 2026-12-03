#!/bin/bash
# Submit one job per sample. Run as:  bash submit.sh
read -p "Notebook (e.g. Measure_r): " nb
read -p "Samples (space-separated): " -a keys
read -p "Sections (comma-separated, blank = all cells): " secs
read -p "Time limit per job [00:45:00]: " t
read -p "GPU or CPU [gpu]: " dev
if [ "${dev,,}" = cpu ]; then
    read -p "Memory for the CPU job [128G]: " mem
    res="--mem=${mem:-128G} --cpus-per-task=32";  export NOGPU=1          # NOGPU tells run_nb.sh to hide the GPU
else
    res="--gres=gpu:l40s:1"
fi
IFS=',' read -ra sec <<< "$secs"
for k in "${keys[@]}"; do KEYS=$k sbatch $res --time="${t:-00:45:00}" run_nb.sh "$nb" "${sec[@]}"; done
