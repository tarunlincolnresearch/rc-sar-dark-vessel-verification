#!/bin/bash
#SBATCH --job-name=finalfigs
#SBATCH --output=/work/users/tgangil/DEA_Demo/logs/finalfigs_%j.log
#SBATCH --error=/work/users/tgangil/DEA_Demo/logs/finalfigs_%j.err
#SBATCH --time=0-01:00:00
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --export=NONE
cd /work/users/tgangil/DEA_Demo
export MPLCONFIGDIR=$PWD/runs/.mpl
R=/work/users/tgangil/conda/envs/rcship/bin/python
mkdir -p figures_final
echo "===== per-axis localisation, final checkpoints ====="
$R -u code/loc_analysis_final.py
echo "===== qualitative figures, RF-DETR final ====="
for m in random missed; do
  $R code/viz_predictions.py runs/final_ckpt/rfdetr_final.json data/yolo_provided --mode $m --conf 0.45 --n 6 \
     --out figures_final/rfdetr_test_$m.png 2>&1 | tail -6
done
ls -l figures_final/
