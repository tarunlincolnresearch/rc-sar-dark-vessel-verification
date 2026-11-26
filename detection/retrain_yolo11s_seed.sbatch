#!/bin/bash
#SBATCH --job-name=y11s_seed
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/y11s_seed_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/y11s_seed_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
export YOLO_CONFIG_DIR=$PWD/runs/.ultralytics MPLCONFIGDIR=$PWD/runs/.mpl HF_HOME=$PWD/runs/.hf OMP_NUM_THREADS=8
R=/work/users/tgangil/conda/envs/rcship/bin/python
echo "start: $(date)  seed $SEED"
$R -u code/retrain_yolo11s_seed.py $SEED
echo "end: $(date)"
