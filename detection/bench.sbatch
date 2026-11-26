#!/bin/bash
#SBATCH --job-name=bench
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/bench_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/bench_%j.err
#SBATCH --time=0-02:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
export YOLO_CONFIG_DIR=$PWD/runs/.ultralytics MPLCONFIGDIR=$PWD/runs/.mpl HF_HOME=$PWD/runs/.hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
R=/work/users/tgangil/conda/envs/rcship/bin/python; F=/work/users/tgangil/conda/envs/rfdetr/bin/python
echo "start: $(date)  node: $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader
echo "===== YOLO efficiency ====="; $R -u code/bench_yolo.py
echo "===== RF-DETR efficiency + test export ====="; $F -u code/rfdetr_bench_export.py
echo "===== RF-DETR rescoring (full/strict) ====="; $R -u code/eval_preds.py runs/rfdetr_medium_15662/test_predictions.json
echo "===== localisation analysis (all models) ====="; $R -u code/loc_analysis.py 2>/dev/null
echo "end: $(date)"
