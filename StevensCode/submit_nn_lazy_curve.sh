#!/bin/bash
# ===== lazy-regime NN learning curves (ensemble-averaged, low-noise) on one-splitting samples =====
#   bash submit_nn_lazy_curve.sh
# 4 tasks: {uu 1-splitting, ttbar decay 1-splitting} x {cparam, thrust}. One L40S each.
# Sync the event files + quantile_spectrum_common.py + nn_lazy_curve.py to $WORK.
set -e
ACCOUNT=aip-yfkahn
VENV=/project/6104763/rasovica/my_env/bin/activate
WORK=$(pwd)
PART=${SCAN_PART:-gpubase_l40s_b3}
GRES=${SCAN_GRES:-gpu:l40s:1}

UU=events_uu_1emit_fix.txt
TT=events_ttbar_decay_1emit_as0137_500.txt

# one line per task:  <events-file> : <output-label> : <target>
TASKS=(
  "$UU:uu_1emit:cparam"
  "$UU:uu_1emit:thrust"
  "$TT:ttbar_decay_1emit:cparam"
  "$TT:ttbar_decay_1emit:thrust"
)
printf '%s\n' "${TASKS[@]}" > _nnlazy_tasks.txt
N=${#TASKS[@]}
echo "nn_lazy: $N tasks (array 0-$((N-1)))  NQ=1024 depth=4 width=4096 ens=10 resamp=3  P->12800 noKRR"

cat > _nnlazy.slurm <<SL
#!/bin/bash
#SBATCH --account=$ACCOUNT
#SBATCH --job-name=nnlazy
#SBATCH --array=0-$((N-1))
#SBATCH --partition=$PART
#SBATCH --gres=$GRES
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --output=nnlazy_%A_%a.out
source $VENV
cd $WORK
export PYTHONUNBUFFERED=1
export NQ=1024 NTK_DEPTH=4 NN_WIDTH=4096 NN_ENSEMBLE=10 NN_RESAMPLE=3
export NN_EPOCHS=20000 NN_LR=40 NN_TOL=2e-4 NTEST=3000 SCAN_N=30000
export DO_KRR=0                       # skip the slow KRR reference this run
export LC_SIZES=100,200,400,800,1600,3200,6400,12800
line=\$(sed -n "\$((SLURM_ARRAY_TASK_ID+1))p" _nnlazy_tasks.txt)
path=\$(echo \$line | cut -d: -f1); label=\$(echo \$line | cut -d: -f2); target=\$(echo \$line | cut -d: -f3)
echo "task \$SLURM_ARRAY_TASK_ID -> \$path (label \$label, target \$target)  GPU \$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python nn_lazy_curve.py --path \$path --label \$label --target \$target
SL

JOB=$(sbatch --parsable _nnlazy.slurm); echo "array job: $JOB"
echo "results: <label>_<target>_nn_lazy.csv   logs: nnlazy_${JOB}_*.out"
