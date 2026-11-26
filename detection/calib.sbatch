#!/bin/bash
#SBATCH --job-name=calib
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=runs/calib/calib_%j.log
cd /work/users/tgangil/DEA_Demo
PY=/work/users/tgangil/conda/envs/rcship/bin/python; O=runs/final_ckpt
$PY code/calib.py rfdetr_final=$O/rfdetr_final.json yolo11m_final=$O/yolo11m_final.json \
    yolo11s_final=$O/yolo11s_mrecipe_final.json cfar=runs/cfar/cfar_test.json \
    --clean data/clean_test_strict.txt --out runs/calib
