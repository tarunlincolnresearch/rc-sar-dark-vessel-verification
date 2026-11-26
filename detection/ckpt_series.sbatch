#!/bin/bash
#SBATCH --job-name=ckpt_series
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/ckpt_series_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/ckpt_series_%j.err
#SBATCH --time=0-08:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
export MPLCONFIGDIR=$PWD/runs/.mpl HF_HOME=$PWD/runs/.hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
R=/work/users/tgangil/conda/envs/rcship/bin/python; F=/work/users/tgangil/conda/envs/rfdetr/bin/python
RD=runs/rfdetr_medium_15662; O=runs/ckpt_series; mkdir -p $O
echo "start: $(date)"
ITEMS=""
for E in 4 9 14 19 24 29 34 39 44 49; do
  [ -f $O/rfdetr_ep$E.json ] || $F -u code/rfdetr_final_export.py $RD/checkpoint_$E.ckpt $O/rfdetr_ep$E.json
  ITEMS="$ITEMS rfdetr_ep$E=$O/rfdetr_ep$E.json"
done
$R -u code/errmodel_v2.py $ITEMS --out $O/errmodels_series.json
echo "end: $(date)"
