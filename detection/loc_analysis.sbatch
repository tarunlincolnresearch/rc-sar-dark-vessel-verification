#!/bin/bash
#SBATCH --job-name=locanal
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/locanal_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/locanal_%j.err
#SBATCH --time=0-01:00:00
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
echo "start: $(date)"
/work/users/tgangil/conda/envs/rcship/bin/python -u code/loc_analysis.py
echo "end: $(date)"
