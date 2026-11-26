#!/usr/bin/env python3
"""Export YOLO test predictions (conf 0.001, max 300 per tile, 1024 px) as COCO-style JSON."""
import glob, json, sys
from ultralytics import YOLO
weights, out = sys.argv[1], sys.argv[2]
fs = sorted(glob.glob('data/yolo_provided/images/test/*.jpg'), key=lambda f: int(f.split('/')[-1][:-4]))
m = YOLO(weights); res = []
for k in range(0, len(fs), 32):
    for f, r in zip(fs[k:k + 32], m.predict(fs[k:k + 32], imgsz=1024, conf=0.001, iou=0.7, max_det=300, device=0, verbose=False)):
        tid = int(f.split('/')[-1][:-4])
        for (x0, y0, x1, y1), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            res.append({'image_id': tid, 'bbox': [x0, y0, x1 - x0, y1 - y0], 'score': float(s), 'category_id': 1})
json.dump(res, open(out, 'w')); print(f'{weights}: {len(res)} predictions for {len(fs)} tiles -> {out}', flush=True)
