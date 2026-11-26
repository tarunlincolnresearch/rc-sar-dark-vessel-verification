#!/bin/bash
#SBATCH --job-name=size
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=runs/size/size_%j.log
cd /work/users/tgangil/DEA_Demo
PY=/work/users/tgangil/conda/envs/rcship/bin/python; O=runs/final_ckpt
$PY code/size_hits.py \
  rfdetr_final=$O/rfdetr_final.json rfdetr_best=$O/rfdetr_best.json rfdetr_final_regular=$O/rfdetr_final_regular.json \
  yolo11m_final=$O/yolo11m_final.json yolo11m_best=$O/yolo11m_best.json \
  yolo11s_light_final=$O/yolo11s_final.json yolo11s_light_best=$O/yolo11s_best.json \
  yolo11s_final=$O/yolo11s_mrecipe_final.json yolo11s_best=$O/yolo11s_mrecipe_best.json \
  cfar=runs/cfar/cfar_test.json \
  --errmodels runs/errmodel_v2/errmodels.json runs/errmodel_v2/errmodels_cfar.json --out runs/size
