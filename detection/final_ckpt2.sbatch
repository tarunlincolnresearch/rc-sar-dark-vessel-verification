#!/bin/bash
#SBATCH --job-name=finalckpt2
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/finalckpt2_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/finalckpt2_%j.err
#SBATCH --time=0-03:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
export YOLO_CONFIG_DIR=$PWD/runs/.ultralytics MPLCONFIGDIR=$PWD/runs/.mpl HF_HOME=$PWD/runs/.hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
R=/work/users/tgangil/conda/envs/rcship/bin/python; F=/work/users/tgangil/conda/envs/rfdetr/bin/python
O=runs/final_ckpt; RD=runs/rfdetr_medium_15662; mkdir -p $O
echo "start: $(date)  node: $(hostname)"
# keep the regular-weights RF-DETR result from the first job under a clear name
[ -f $O/rfdetr_final.json ] && mv $O/rfdetr_final.json $O/rfdetr_final_regular.json
echo "===== YOLO exports via Ultralytics validation on the test split (as in the paper) ====="
$R -u code/yolo_val_export.py runs/yolo11s_15659/weights/best.pt yolo11s_best
$R -u code/yolo_val_export.py runs/yolo11s_15659/weights/last.pt yolo11s_final
$R -u code/yolo_val_export.py v2/runs/v2_15729/weights/best.pt  yolo11m_best
$R -u code/yolo_val_export.py v2/runs/v2_15729/weights/last.pt  yolo11m_final
echo "===== RF-DETR final averaged (EMA) weights ====="
$F -u code/rfdetr_final_export.py $RD/last_ema.pth $O/rfdetr_final.json
echo "===== cross-check with the paper's scorer ====="
for n in yolo11s_best yolo11s_final yolo11m_best yolo11m_final rfdetr_best rfdetr_final rfdetr_final_regular; do
  $R -u code/eval_preds.py $O/$n.json 2>&1 | tail -2; done
echo "===== consistent scoring + Stage 2 error models ====="
$R -u code/final_ckpt_eval.py yolo11s_best=$O/yolo11s_best.json yolo11s_final=$O/yolo11s_final.json \
   yolo11m_best=$O/yolo11m_best.json yolo11m_final=$O/yolo11m_final.json \
   rfdetr_best=$O/rfdetr_best.json rfdetr_final=$O/rfdetr_final.json rfdetr_final_regular=$O/rfdetr_final_regular.json \
   --out $O/final_ckpt_results.json
echo "end: $(date)"
