# Range-Compressed SAR Ship Detection and Dark-Vessel Verification

Code accompanying the article submitted to MDPI *Sensors* (2026):
detector error models on range-compressed Sentinel-1 data (RCShip-1.0) and their effect on
SAR–AIS tracking and dark-vessel verification.

## Repository structure
- `detection/` – detector training and evaluation (RF-DETR, YOLO11), CFAR baseline,
  duplicate-tile audit, calibration, error-model estimation, Slurm job scripts (HPC).
- `simulation/` – SAR–AIS tracking and verification simulator (`sar_ais_tracking_v7.py`),
  experiment runner (`run_v9.sh`) and statistical analysis (`analysis_final.py`).
- `simulation/figures/` – scripts that reproduce the figures of the paper.
- `simulation/results/` – measured error models, operating points and final tables.

## Data
- **RCShip-1.0** range-compressed Sentinel-1 dataset: available from its original authors
  (see the reference in the paper); it is not redistributed here.
- **AIS data**: public historical AIS data from the Danish Maritime Authority
  (http://web.ais.dk/aisdata/).
- Trained model weights and raw simulation outputs are available from the corresponding
  author on reasonable request.

## Environment
Python 3; packages listed in `requirements.txt`. Paths in the scripts point to the
original machines and must be adapted.

## Acknowledgement
Computations were carried out on the high-performance computing facilities of the
University of Lincoln.
