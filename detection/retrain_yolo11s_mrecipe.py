#!/usr/bin/env python3
"""Retrain YOLO11s with exactly the YOLO11m training recipe (read from YOLO11m's args.yaml),
so the two YOLO models differ only in size. Resumable: if a previous job was stopped by the
time limit, this continues from runs/yolo11s_mrecipe/weights/last.pt. Reports the final checkpoint."""
import os, sys, yaml
from ultralytics import YOLO
last = 'runs/yolo11s_mrecipe/weights/last.pt'
if os.path.exists(last):
    print('resuming from', last, flush=True)
    try:
        YOLO(last).train(resume=True)
    except Exception as e:                      # raised when training had already finished
        print('nothing to resume:', e, flush=True)
    print('final weights:', last, flush=True); sys.exit(0)
root = os.path.abspath('data/yolo_provided')
for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
    if not os.path.isdir(os.path.join(root, sub)):
        sys.exit(f'missing {root}/{sub}; contents of {root}: {sorted(os.listdir(root))}')
os.makedirs('runs', exist_ok=True)
data_yaml = os.path.abspath('runs/yolo11s_mrecipe_data.yaml')
yaml.safe_dump({'path': root, 'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
                'names': {0: 'ship'}}, open(data_yaml, 'w'))
src = 'v2/runs/v2_15729/args.yaml'
args = yaml.safe_load(open(src))
print('YOLO11m trained with data =', args.get('data'), '-> using', data_yaml, flush=True)
for k in ('model', 'project', 'name', 'save_dir', 'resume', 'mode', 'task', 'exist_ok', 'device', 'data'):
    args.pop(k, None)
w = next((p for p in ('yolo11s.pt', 'weights/yolo11s.pt', os.path.expanduser('~/yolo11s.pt')) if os.path.exists(p)), None)
if w is None:
    sys.exit('yolo11s.pt (COCO-pretrained) not found - download it on the login node first')
print('recipe from', src, '->', {k: args.get(k) for k in ('epochs', 'imgsz', 'batch', 'mosaic', 'scale', 'lr0', 'optimizer', 'patience', 'cos_lr', 'single_cls')}, flush=True)
YOLO(w).train(data=data_yaml, **args, project=os.path.abspath('runs'), name='yolo11s_mrecipe', exist_ok=True, device=0)
print('final weights:', last, flush=True)
