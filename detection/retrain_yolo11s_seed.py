#!/usr/bin/env python3
"""Training-seed variance (journal extension): retrain YOLO11s with exactly the YOLO11m recipe (read from YOLO11m's
args.yaml, as retrain_yolo11s_mrecipe.py) but a different random seed. Final weights are used (no validation selection).
Usage: python code/retrain_yolo11s_seed.py SEED"""
import os, sys, yaml
from ultralytics import YOLO
seed = int(sys.argv[1])
src = 'v2/runs/v2_15729/args.yaml'
args = yaml.safe_load(open(src))
for k in ('model', 'project', 'name', 'save_dir', 'resume', 'mode', 'task', 'exist_ok', 'device', 'seed'):
    args.pop(k, None)
# the YOLO11m job trained from a node-local copy of data/yolo_provided (/tmp/...), which no longer exists:
# use the project's copy of the same dataset; every other recipe setting is unchanged
if not os.path.exists(args['data']):
    args['data'] = os.path.abspath('data/yolo_provided/data.yaml')
print('data:', args['data'], flush=True)
w = next((p for p in ('yolo11s.pt', 'weights/yolo11s.pt', os.path.expanduser('~/yolo11s.pt')) if os.path.exists(p)), None)
if w is None:
    sys.exit('yolo11s.pt (COCO-pretrained) not found')
print('recipe from', src, 'seed', seed, '->', {k: args.get(k) for k in ('epochs', 'imgsz', 'batch', 'mosaic', 'scale', 'lr0', 'optimizer', 'patience', 'deterministic')}, flush=True)
YOLO(w).train(**args, seed=seed, project=os.path.abspath('runs'), name=f'yolo11s_mrecipe_seed{seed}', exist_ok=True, device=0)
print(f'final weights: runs/yolo11s_mrecipe_seed{seed}/weights/last.pt', flush=True)
