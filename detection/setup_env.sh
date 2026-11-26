#!/bin/bash
# setup_env.sh -- run this ONCE on the LOGIN NODE (it needs internet).
# Compute nodes on most clusters have no outbound network, so everything that
# has to be downloaded must be downloaded here.
#
#   bash setup_env.sh
#
set -euo pipefail

ENV_NAME=rcship
PROJECT="$HOME/rcship"
mkdir -p "$PROJECT/logs"
cd "$PROJECT"

# ---------------------------------------------------------------- conda env
# If your site has no conda, `python -m venv $PROJECT/venv` works fine instead.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda create -y -n "$ENV_NAME" python=3.11
conda activate "$ENV_NAME"

# --- stage 1: dependencies needed for the AUDIT scripts only (01/02/03).
# Install these first and run the audit before touching the DL stack -- you may
# discover the data needs different handling and save yourself a reinstall.
pip install --upgrade pip
pip install numpy pillow matplotlib scipy pyyaml tqdm

# --- stage 2: training stack.
# TODO: match the cu-index to the CUDA your cluster's driver supports
#       (`nvidia-smi` top-right shows the max CUDA version).
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics

# ---------------------------------------------------------------- pre-fetch weights
# Compute nodes can't download these. Pull them now; they land in $PWD.
echo "pre-downloading checkpoints (compute nodes are offline) ..."
for w in yolo11n.pt yolo11s.pt yolo11m.pt; do
  python - <<PY
from ultralytics import YOLO
YOLO("$w")
print("ok $w")
PY
done

# Ultralytics also silently downloads yolo11n.pt for its AMP check at train time.
# Having it in the working directory prevents that call from failing offline.
ls -la ./*.pt

# ---------------------------------------------------------------- verify
python -c "import torch, ultralytics; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__)"

cat <<'MSG'

Environment ready.

Next:
  1. Unpack the dataset into $SCRATCH (NOT $HOME -- quota).
       cd $SCRATCH && unzip ~/downloads/RCShip-1.0.zip -d RCShip-1.0
  2. Audit it:
       conda activate rcship
       python 01_inventory.py $SCRATCH/RCShip-1.0 --out inventory_out
       less inventory_out/report.txt
  3. Convert + split (leak-free):
       python 02_to_yolo.py $SCRATCH/RCShip-1.0 \
           --out $SCRATCH/rcship_yolo_scene --split-mode scene
  4. LOOK at the data:
       python 03_contact_sheet.py $SCRATCH/rcship_yolo_scene \
           --split train --n 16 --prefer-nonempty
       # scp the png to your laptop and actually open it
  5. Only then:  mkdir -p logs && sbatch train.sbatch
MSG