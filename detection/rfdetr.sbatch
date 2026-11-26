#!/bin/bash -l
#SBATCH --job-name=rcship_rfdetr
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/rfdetr_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/rfdetr_%j.err
#SBATCH --time=0-20:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --export=NONE
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=TGangil@lincoln.ac.uk

set -euo pipefail
unset -f conda 2>/dev/null || true

echo "=============================================="
echo "RF-DETR  job=$SLURM_JOB_ID node=$SLURMD_NODENAME"
echo "start: $(date)"
echo "=============================================="

export PATH="/work/users/tgangil/conda/envs/rfdetr/bin:$PATH"
echo "python: $(which python)"

cd /work/users/tgangil/DEA_Demo/code
export MPLCONFIGDIR=/work/users/tgangil/DEA_Demo/runs/.mpl
export TORCH_HOME=/work/users/tgangil/DEA_Demo/runs/.torch
export HF_HUB_OFFLINE=1
mkdir -p "$MPLCONFIGDIR" "$TORCH_HOME"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch;assert torch.cuda.is_available();print('cuda ok',torch.cuda.get_device_name(0))"

DS=/work/users/tgangil/DEA_Demo/data/rfdetr_coco
OUT=/work/users/tgangil/DEA_Demo/runs/rfdetr_medium_${SLURM_JOB_ID}

LOCAL="${SLURM_TMPDIR:-${TMPDIR:-}}"
if [[ -n "$LOCAL" && -d "$LOCAL" ]]; then
  STAGE="$LOCAL/rfdetr_${SLURM_JOB_ID}"
  NEED=$(du -sk -L "$DS" | cut -f1)
  FREE=$(df -k --output=avail "$LOCAL" | tail -1)
  if (( FREE > NEED + 2000000 )); then
    echo "staging to $STAGE ..."
    mkdir -p "$STAGE"
    cp -rL "$DS"/. "$STAGE"/
    DS="$STAGE"
    trap 'rm -rf "$STAGE"' EXIT
    echo "staged."
  else
    echo "not enough space in $LOCAL (need ${NEED}K, free ${FREE}K) - reading from $DS"
  fi
fi

python 05_train_rfdetr.py \
  --dataset    "$DS" \
  --out        "$OUT" \
  --model      medium \
  --resolution 1024 \
  --epochs     50 \
  --batch      8 \
  --accum      2 \
  --workers    4 \
  --patience   10

echo ""
echo "=============================================="
echo "end: $(date)"
echo "results: $OUT"
echo "=============================================="
