#!/bin/bash
#SBATCH --job-name=cfar
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=runs/cfar/cfar_%j.log
cd /work/users/tgangil/DEA_Demo
PY=/work/users/tgangil/conda/envs/rcship/bin/python
$PY code/cfar_baseline.py --out runs/cfar --n-val 600 --workers 16
$PY code/errmodel_v2.py cfar=runs/cfar/cfar_test.json --out runs/errmodel_v2/errmodels_cfar.json
