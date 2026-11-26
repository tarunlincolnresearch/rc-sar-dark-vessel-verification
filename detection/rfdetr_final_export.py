#!/usr/bin/env python3
"""Export RF-DETR test predictions for a given checkpoint (resolution 1024, threshold 0.001).
Converts a Lightning-style checkpoint without a 'model' entry into the format RF-DETR loads."""
import glob, json, re, sys, torch
from PIL import Image
from rfdetr import RFDETRMedium
ckpt, out = sys.argv[1], sys.argv[2]
txt = open('runs/rfdetr_medium_15662/training_config.json').read()
nc = re.search(r'"num_classes":\s*(\d+)', txt); nc = int(nc.group(1)) if nc else None
c = torch.load(ckpt, map_location='cpu', weights_only=False)
print('checkpoint keys:', list(c.keys())[:10] if isinstance(c, dict) else type(c), flush=True)
if isinstance(c, dict) and 'model' not in c and 'state_dict' in c:
    sd = {k[len('model.'):]: v for k, v in c['state_dict'].items() if k.startswith('model.')} or c['state_dict']
    ckpt = ckpt + '.converted.pth'; torch.save({'model': sd, 'args': c.get('args')}, ckpt)
    print('converted Lightning state_dict ->', ckpt, flush=True)
kw = {'pretrain_weights': ckpt, 'resolution': 1024}
if nc:
    kw['num_classes'] = nc
print('loading with', kw, flush=True)
m = RFDETRMedium(**kw)
fs = sorted(glob.glob('data/yolo_provided/images/test/*.jpg'), key=lambda f: int(f.split('/')[-1][:-4]))
res = []
for k, f in enumerate(fs):
    d = m.predict(Image.open(f).convert('RGB'), threshold=0.001)
    for (x0, y0, x1, y1), s in zip(d.xyxy.tolist(), d.confidence.tolist()):
        res.append({'image_id': int(f.split('/')[-1][:-4]), 'bbox': [x0, y0, x1 - x0, y1 - y0], 'score': float(s), 'category_id': 1})
    if k == 19:
        print(f'  sanity: first 20 tiles -> {sum(1 for o in res if o["score"] > 0.5)} detections with score > 0.5', flush=True)
json.dump(res, open(out, 'w')); print(f'{ckpt}: {len(res)} predictions -> {out}', flush=True)
