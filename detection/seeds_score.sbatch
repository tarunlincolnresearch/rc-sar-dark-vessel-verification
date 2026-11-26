#!/bin/bash
#SBATCH --job-name=seeds_sc
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/seeds_score_%j.log
#SBATCH --time=03:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
export YOLO_CONFIG_DIR=$PWD/runs/.ultralytics MPLCONFIGDIR=$PWD/runs/.mpl OMP_NUM_THREADS=8
R=/work/users/tgangil/conda/envs/rcship/bin/python; O=runs/final_ckpt
for S in 1 2; do $R -u code/yolo_val_export.py runs/yolo11s_mrecipe_seed$S/weights/last.pt yolo11s_seed${S}_final; done
M="yolo11s_final=$O/yolo11s_mrecipe_final.json yolo11s_seed1_final=$O/yolo11s_seed1_final.json yolo11s_seed2_final=$O/yolo11s_seed2_final.json"
echo "===== all test tiles"
$R -u code/errmodel_v2.py $M --out runs/errmodel_v2/errmodels_seeds_full.json
echo "===== clean test tiles"
$R -u code/errmodel_v2.py $M --tiles data/clean_test_strict.txt --out runs/errmodel_v2/errmodels_seeds_clean.json
