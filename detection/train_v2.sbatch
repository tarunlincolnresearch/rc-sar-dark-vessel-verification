#!/bin/bash -l
#SBATCH --job-name=rcship_v2
#SBATCH --output=/work/users/tgangil/DEA_Demo/v2/logs/v2_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/v2/logs/v2_%j.err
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

V2=/work/users/tgangil/DEA_Demo/v2

echo "=============================================="
echo "RCShip v2  job=$SLURM_JOB_ID node=$SLURMD_NODENAME"
echo "start: $(date)"
echo "=============================================="

export PATH="/work/users/tgangil/conda/envs/rcship/bin:$PATH"
echo "python: $(which python)"

cd /work/users/tgangil/DEA_Demo/code
export YOLO_CONFIG_DIR=$V2/.ultralytics
export MPLCONFIGDIR=$V2/.mpl
export TORCH_HOME=$V2/.torch
export HF_HUB_OFFLINE=1
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$TORCH_HOME" "$V2/logs" "$V2/runs"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch;assert torch.cuda.is_available();print('cuda ok',torch.cuda.get_device_name(0))"

DATA=/work/users/tgangil/DEA_Demo/data/yolo_provided/data.yaml

LOCAL="${SLURM_TMPDIR:-${TMPDIR:-}}"
if [[ -n "$LOCAL" && -d "$LOCAL" ]]; then
  STAGE="$LOCAL/v2_${SLURM_JOB_ID}"
  NEED=$(du -sk -L /work/users/tgangil/DEA_Demo/data/yolo_provided | cut -f1)
  FREE=$(df -k --output=avail "$LOCAL" | tail -1)
  if (( FREE > NEED + 2000000 )); then
    echo "staging to $STAGE ..."
    mkdir -p "$STAGE"
    cp -rL /work/users/tgangil/DEA_Demo/data/yolo_provided/. "$STAGE"/
    sed -i "s|^path: .*|path: $STAGE|" "$STAGE/data.yaml"
    DATA="$STAGE/data.yaml"
    trap 'rm -rf "$STAGE"' EXIT
    echo "staged."
  else
    echo "insufficient space, reading from /work"
  fi
fi

python 06_train_v2.py \
  --data     "$DATA" \
  --model    yolo11m.pt \
  --imgsz    1024 \
  --epochs   300 \
  --batch    24 \
  --workers  4 \
  --device   0 \
  --project  "$V2/runs" \
  --name     "v2_${SLURM_JOB_ID}" \
  --patience 60 \
  --mosaic   1.0 \
  --close-mosaic 15 \
  --fliplr   0.5 \
  --flipud   0.5 \
  --scale    0.5

echo ""
echo "=============================================="
echo "end: $(date)"
echo "results: $V2/runs/v2_${SLURM_JOB_ID}"
echo "=============================================="
