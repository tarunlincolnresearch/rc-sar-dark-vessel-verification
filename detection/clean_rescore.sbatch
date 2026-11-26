#!/bin/bash
#SBATCH --job-name=clean
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=runs/size_clean/clean_%j.log
cd /work/users/tgangil/DEA_Demo
PY=/work/users/tgangil/conda/envs/rcship/bin/python; O=runs/final_ckpt; CL=data/clean_test_strict.txt
M="rfdetr_final=$O/rfdetr_final.json rfdetr_best=$O/rfdetr_best.json rfdetr_final_regular=$O/rfdetr_final_regular.json \
   yolo11m_final=$O/yolo11m_final.json yolo11m_best=$O/yolo11m_best.json \
   yolo11s_light_final=$O/yolo11s_final.json yolo11s_light_best=$O/yolo11s_best.json \
   yolo11s_final=$O/yolo11s_mrecipe_final.json yolo11s_best=$O/yolo11s_mrecipe_best.json cfar=runs/cfar/cfar_test.json"
echo "=== detectors on clean tiles"
$PY code/errmodel_v2.py $M --tiles $CL --out runs/errmodel_v2/errmodels_clean.json
echo "=== RF-DETR checkpoint series on clean tiles"
SER=""; for f in runs/ckpt_series/rfdetr_ep*.json; do SER="$SER $(basename $f .json)=$f"; done
$PY code/errmodel_v2.py $SER --tiles $CL --out runs/ckpt_series/errmodels_series_clean.json
echo "=== size table and confidence intervals on clean tiles"
$PY code/size_hits.py $M --errmodels runs/errmodel_v2/errmodels_clean.json --tiles $CL --out runs/size_clean
