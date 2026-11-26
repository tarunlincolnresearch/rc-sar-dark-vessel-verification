#!/bin/bash
#SBATCH --job-name=y11s_mrec
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/y11s_mrecipe_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/y11s_mrecipe_%j.err
#SBATCH --time=3-00:00:00
#SBATCH --qos=long
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
export YOLO_CONFIG_DIR=$PWD/runs/.ultralytics MPLCONFIGDIR=$PWD/runs/.mpl HF_HOME=$PWD/runs/.hf OMP_NUM_THREADS=8
R=/work/users/tgangil/conda/envs/rcship/bin/python; O=runs/final_ckpt
mkdir -p $O
echo "start: $(date)"
$R -u code/retrain_yolo11s_mrecipe.py || { echo "training failed - stopping"; exit 1; }
$R -u code/yolo_export.py runs/yolo11s_mrecipe/weights/last.pt $O/yolo11s_mrecipe_final.json
$R -u code/eval_preds.py $O/yolo11s_mrecipe_final.json 2>&1 | tail -3
$R -u code/final_ckpt_eval.py yolo11s_mrecipe_final=$O/yolo11s_mrecipe_final.json --out $O/yolo11s_mrecipe_results.json
echo "end: $(date)"
