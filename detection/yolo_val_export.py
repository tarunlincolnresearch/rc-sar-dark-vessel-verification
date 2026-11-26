#!/usr/bin/env python3
"""Export YOLO test predictions with Ultralytics' own validation routine on the test split -
the exact procedure that produced the paper's YOLO numbers (imgsz 1024, conf 0.001, NMS IoU 0.7)."""
import glob, os, shutil, sys
from ultralytics import YOLO
w, name = sys.argv[1], sys.argv[2]
proj = os.path.abspath('runs/final_ckpt_val')
r = YOLO(w).val(data='data/yolo_provided/data.yaml', split='test', imgsz=1024, batch=16, conf=0.001, iou=0.7,
                save_json=True, plots=False, project=proj, name=name, exist_ok=True, verbose=False)
cands = [os.path.join(proj, name, 'predictions.json')] + sorted(
    glob.glob(os.path.expanduser(f'/work/users/tgangil/runs/detect/**/{name}/predictions.json'), recursive=True))
src = next((c for c in cands if os.path.exists(c)), None)
if src is None:
    sys.exit(f'predictions.json not found for {name}; looked in {cands}')
shutil.copy(src, f'runs/final_ckpt/{name}.json')
print(f'{w}: ultralytics AP50={r.box.map50:.4f} AP50-95={r.box.map:.4f} -> runs/final_ckpt/{name}.json', flush=True)
