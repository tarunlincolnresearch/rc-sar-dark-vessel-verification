#!/bin/bash
#SBATCH --job-name=finalckpt
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/finalckpt_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/finalckpt_%j.err
#SBATCH --time=0-03:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
export YOLO_CONFIG_DIR=$PWD/runs/.ultralytics MPLCONFIGDIR=$PWD/runs/.mpl HF_HOME=$PWD/runs/.hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
R=/work/users/tgangil/conda/envs/rcship/bin/python; F=/work/users/tgangil/conda/envs/rfdetr/bin/python
O=runs/final_ckpt; mkdir -p $O
echo "start: $(date)  node: $(hostname)"
echo "===== checkpoints available ====="
ls -la runs/yolo11s_15659/weights/ v2/runs/v2_15729/weights/ runs/rfdetr_medium_15662/ | grep -E "\.pt|\.pth|\.ckpt"
# RF-DETR final (last-epoch) checkpoint: explicit names first, else the newest non-'best' checkpoint
RD=runs/rfdetr_medium_15662; RF=""
for n in checkpoint.pth last.ckpt checkpoint_last.pth last.pth; do [ -f $RD/$n ] && { RF=$RD/$n; break; }; done
[ -z "$RF" ] && RF=$(ls -t $RD/*.pth $RD/*.ckpt 2>/dev/null | grep -v -i best | grep -v converted | head -1)
echo "RF-DETR final checkpoint: ${RF:-NOT FOUND}"

echo "===== YOLO exports (same exporter for best and final) ====="
$R -u code/yolo_export.py runs/yolo11s_15659/weights/best.pt $O/yolo11s_best.json
$R -u code/yolo_export.py runs/yolo11s_15659/weights/last.pt $O/yolo11s_final.json
$R -u code/yolo_export.py v2/runs/v2_15729/weights/best.pt  $O/yolo11m_best.json
$R -u code/yolo_export.py v2/runs/v2_15729/weights/last.pt  $O/yolo11m_final.json
echo "===== RF-DETR exports ====="
cp $RD/test_predictions.json $O/rfdetr_best.json 2>/dev/null || $F -u code/rfdetr_final_export.py $RD/checkpoint_best_total.pth $O/rfdetr_best.json
[ -n "$RF" ] && $F -u code/rfdetr_final_export.py $RF $O/rfdetr_final.json

echo "===== cross-check with the paper's scorer (code/eval_preds.py) ====="
for j in $O/*.json; do $R -u code/eval_preds.py $j 2>&1 | tail -3; done
echo "===== consistent scoring + Stage 2 error models ====="
$R -u code/final_ckpt_eval.py yolo11s_best=$O/yolo11s_best.json yolo11s_final=$O/yolo11s_final.json \
   yolo11m_best=$O/yolo11m_best.json yolo11m_final=$O/yolo11m_final.json \
   rfdetr_best=$O/rfdetr_best.json rfdetr_final=$O/rfdetr_final.json --out $O/final_ckpt_results.json
echo "end: $(date)"
