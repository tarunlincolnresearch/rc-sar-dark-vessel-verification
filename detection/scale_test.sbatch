#!/bin/bash
#SBATCH --job-name=scaletest
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/scaletest_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/scaletest_%j.err
#SBATCH --time=0-02:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
export YOLO_CONFIG_DIR=/work/users/tgangil/DEA_Demo/runs/.ultralytics MPLCONFIGDIR=/work/users/tgangil/DEA_Demo/runs/.mpl
PY=/work/users/tgangil/conda/envs/rcship/bin/python
echo "start: $(date)  node: $(hostname)"
$PY -u code/scale_test.py 2>&1 | grep -E "RESULT|Error|error"
echo "=== COCO rescoring on full + strict ==="
$PY -u code/eval_preds.py $(ls runs/scale_test/*/predictions.json | sort -V)
echo "end: $(date)"
