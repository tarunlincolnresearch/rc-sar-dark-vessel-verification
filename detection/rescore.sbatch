#!/bin/bash
#SBATCH --job-name=rescore
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/rescore_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/rescore_%j.err
#SBATCH --time=0-00:30:00
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
echo "start: $(date)"
/work/users/tgangil/conda/envs/rcship/bin/python -u code/rescore.py
echo "end: $(date)"
