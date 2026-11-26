#!/bin/bash -l
#SBATCH --job-name=rcship_eval
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/eval_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/eval_%j.err
#SBATCH --time=00:20:00
#SBATCH --qos=short
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --export=NONE

set -euo pipefail
unset -f conda 2>/dev/null || true

export PATH="/work/users/tgangil/conda/envs/rcship/bin:$PATH"
cd /work/users/tgangil/DEA_Demo/code
export MPLCONFIGDIR=/work/users/tgangil/DEA_Demo/runs/.mpl
export YOLO_CONFIG_DIR=/work/users/tgangil/DEA_Demo/runs/.ultralytics
mkdir -p "$MPLCONFIGDIR" "$YOLO_CONFIG_DIR"

echo "node: $SLURMD_NODENAME  start: $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader

W=/work/users/tgangil/DEA_Demo/runs/yolo11s_15659/weights/best.pt
D=/work/users/tgangil/DEA_Demo/data/yolo_provided/data.yaml

python - <<'PY'
from ultralytics import YOLO
W="/work/users/tgangil/DEA_Demo/runs/yolo11s_15659/weights/best.pt"
D="/work/users/tgangil/DEA_Demo/data/yolo_provided/data.yaml"
m = YOLO(W)
n = sum(p.numel() for p in m.model.parameters())
print(f"\nparameters: {n/1e6:.2f}M")

for split in ("val", "test"):
    r = m.val(data=D, split=split, imgsz=1024, batch=16, device=0,
              save_json=True, plots=True, conf=0.001, iou=0.7,
              project="/work/users/tgangil/DEA_Demo/runs",
              name=f"eval_{split}", exist_ok=True)
    print(f"\n===== {split.upper()} =====")
    print(f"  AP50     {r.box.map50:.4f}")
    print(f"  AP50-95  {r.box.map:.4f}")
    print(f"  AP75     {r.box.map75:.4f}")
    print(f"  P        {r.box.mp:.4f}")
    print(f"  R        {r.box.mr:.4f}")
    print(f"  speed    {r.speed}")
PY

echo "end: $(date)"
