#!/bin/bash -l
#SBATCH --job-name=rcship_smoke
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/smoke_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/smoke_%j.err
#SBATCH --time=0-00:30:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=TGangil@lincoln.ac.uk
#SBATCH --export=NONE

set -euo pipefail
unset -f conda 2>/dev/null || true

echo "=============================================="
echo "RCShip smoke test  job=$SLURM_JOB_ID node=$SLURMD_NODENAME"
echo "start: $(date)"
echo "3 epochs on 2% of train. Expect 5-10 min."
echo "=============================================="

module purge
export PATH="/work/users/tgangil/conda/envs/rcship/bin:$PATH"
echo "python: $(which python)"

cd /work/users/tgangil/DEA_Demo/code
source paths.env
mkdir -p "$RCSHIP_RUNS" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$TORCH_HOME" "$HF_HOME"
export HF_HUB_OFFLINE=1

echo ""
echo "-- gpu"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
python -c "
import torch
assert torch.cuda.is_available(), 'GPU NOT VISIBLE'
print('  torch:', torch.__version__, '| cuda:', torch.version.cuda)
print('  gpu  :', torch.cuda.get_device_name(0))
print('  vram :', round(torch.cuda.get_device_properties(0).total_memory/1e9,1), 'GB')
"

echo ""
echo "-- dataset"
for s in train val test; do
  echo "  $s: $(ls $RCSHIP_YOLO_PROVIDED/images/$s | wc -l) images"
done

echo ""
echo "-- train"
python 04_train.py \
  --data     "$RCSHIP_YOLO_PROVIDED/data.yaml" \
  --model    yolo11n.pt \
  --imgsz    1024 \
  --epochs   3 \
  --batch    8 \
  --fraction 0.02 \
  --workers  "${SLURM_CPUS_PER_TASK:-8}" \
  --device   0 \
  --project  "$RCSHIP_RUNS" \
  --name     "smoke_${SLURM_JOB_ID}" \
  --patience 100

echo ""
echo "=============================================="
echo "end: $(date)"
echo "results: $RCSHIP_RUNS/smoke_${SLURM_JOB_ID}"
echo "=============================================="
