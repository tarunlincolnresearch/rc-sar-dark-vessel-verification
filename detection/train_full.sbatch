#!/bin/bash -l
#SBATCH --job-name=rcship_yolo11s
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/train_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/train_%j.err
#SBATCH --time=0-20:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=TGangil@lincoln.ac.uk
#SBATCH --export=NONE

set -euo pipefail
unset -f conda 2>/dev/null || true

echo "=============================================="
echo "RCShip YOLOv11s  job=$SLURM_JOB_ID node=$SLURMD_NODENAME"
echo "start: $(date)"
echo "=============================================="

module purge
export PATH="/work/users/tgangil/conda/envs/rcship/bin:$PATH"
echo "python: $(which python)"

cd /work/users/tgangil/DEA_Demo/code
source paths.env
mkdir -p "$RCSHIP_RUNS" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$TORCH_HOME" "$HF_HOME"
export HF_HUB_OFFLINE=1

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch;assert torch.cuda.is_available();print('cuda ok',torch.cuda.get_device_name(0))"

DATA="$RCSHIP_YOLO_PROVIDED/data.yaml"

LOCAL="${SLURM_TMPDIR:-${TMPDIR:-}}"
if [[ -n "$LOCAL" && -d "$LOCAL" ]]; then
  echo "staging to node-local $LOCAL ..."
  cp -rL "$RCSHIP_YOLO_PROVIDED" "$LOCAL/ds"
  sed -i "s|^path: .*|path: $LOCAL/ds|" "$LOCAL/ds/data.yaml"
  DATA="$LOCAL/ds/data.yaml"
  echo "staged."
fi

python 04_train.py \
  --data     "$DATA" \
  --model    yolo11s.pt \
  --imgsz    1024 \
  --epochs   150 \
  --batch    32 \
  --workers  4 \
  --device   0 \
  --project  "$RCSHIP_RUNS" \
  --name     "yolo11s_${SLURM_JOB_ID}" \
  --patience 40

echo ""
echo "=============================================="
echo "end: $(date)"
echo "results: $RCSHIP_RUNS/yolo11s_${SLURM_JOB_ID}"
echo "=============================================="
