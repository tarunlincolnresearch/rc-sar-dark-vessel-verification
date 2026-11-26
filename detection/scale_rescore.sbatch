#!/bin/bash
#SBATCH --job-name=scalerescore
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/scalerescore_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/scalerescore_%j.err
#SBATCH --time=0-00:30:00
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
/work/users/tgangil/conda/envs/rcship/bin/python -u code/eval_preds.py runs/scale_test/y11m_512/predictions.json runs/scale_test/y11m_640/predictions.json runs/scale_test/y11m_768/predictions.json runs/scale_test/y11m_896/predictions.json runs/scale_test/y11m_1024/predictions.json runs/scale_test/y11s_512/predictions.json runs/scale_test/y11s_640/predictions.json runs/scale_test/y11s_768/predictions.json runs/scale_test/y11s_896/predictions.json runs/scale_test/y11s_1024/predictions.json 
