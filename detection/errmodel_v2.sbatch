#!/bin/bash
#SBATCH --job-name=errmodel_v2
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/errmodel_v2_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/errmodel_v2_%j.err
#SBATCH --time=0-03:00:00
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
cd /work/users/tgangil/DEA_Demo
R=/work/users/tgangil/conda/envs/rcship/bin/python; O=runs/final_ckpt
echo "start: $(date)"
$R -u code/errmodel_v2.py \
  rfdetr_final=$O/rfdetr_final.json rfdetr_best=$O/rfdetr_best.json rfdetr_final_regular=$O/rfdetr_final_regular.json \
  yolo11m_final=$O/yolo11m_final.json yolo11m_best=$O/yolo11m_best.json \
  yolo11s_light_final=$O/yolo11s_final.json yolo11s_light_best=$O/yolo11s_best.json \
  yolo11s_final=$O/yolo11s_mrecipe_final.json yolo11s_best=$O/yolo11s_mrecipe_best.json \
  --out runs/errmodel_v2/errmodels.json
echo "end: $(date)"
