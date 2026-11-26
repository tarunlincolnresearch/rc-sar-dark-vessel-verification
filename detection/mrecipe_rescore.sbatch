#!/bin/bash
#SBATCH --job-name=mrec_rescore
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/mrec_rescore_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/mrec_rescore_%j.err
#SBATCH --time=0-01:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
export YOLO_CONFIG_DIR=$PWD/runs/.ultralytics MPLCONFIGDIR=$PWD/runs/.mpl OMP_NUM_THREADS=8
R=/work/users/tgangil/conda/envs/rcship/bin/python; O=runs/final_ckpt
echo "start: $(date)"
$R -u code/yolo_val_export.py runs/yolo11s_mrecipe/weights/last.pt yolo11s_mrecipe_final
$R -u code/yolo_val_export.py runs/yolo11s_mrecipe/weights/best.pt yolo11s_mrecipe_best
for n in yolo11s_mrecipe_final yolo11s_mrecipe_best; do $R -u code/eval_preds.py $O/$n.json 2>&1 | tail -2; done
$R -u code/final_ckpt_eval.py yolo11s_mrecipe_final=$O/yolo11s_mrecipe_final.json yolo11s_mrecipe_best=$O/yolo11s_mrecipe_best.json \
   --out $O/yolo11s_mrecipe_results.json
echo "end: $(date)"
