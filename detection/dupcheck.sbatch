#!/bin/bash
#SBATCH --job-name=dupcheck
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/dupcheck_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/dupcheck_%j.err
#SBATCH --time=0-01:00:00
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
echo "start: $(date)  node: $(hostname)"
head -3 data/RCShip-1.0/tile_hashes.txt
/work/users/tgangil/conda/envs/rcship/bin/python -u code/dupcheck.py
echo "end: $(date)"
