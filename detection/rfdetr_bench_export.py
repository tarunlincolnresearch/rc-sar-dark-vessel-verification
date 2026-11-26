import time, glob, json, re, torch
from PIL import Image
from rfdetr import RFDETRMedium
txt = open('runs/rfdetr_medium_15662/training_config.json').read()
nc = re.search(r'"num_classes":\s*(\d+)', txt); nc = int(nc.group(1)) if nc else None
print('num_classes in training config:', nc, flush=True)
kw = {'pretrain_weights': 'runs/rfdetr_medium_15662/checkpoint_best_total.pth'}
if nc: kw['num_classes'] = nc
res = re.search(r'"resolution":\s*(\d+)', txt)
kw['resolution'] = int(res.group(1)) if res else 1024
print('loading with', kw, flush=True)
m = RFDETRMedium(**kw)
net = next((o for o in (getattr(getattr(m, 'model', None), 'model', None), getattr(m, 'model', None)) if isinstance(o, torch.nn.Module)), None)
print('RF-DETR M: params %.2fM' % (sum(p.numel() for p in net.parameters())/1e6) if net is not None else 'RF-DETR params: module not found', flush=True)
fs = sorted(glob.glob('data/yolo_provided/images/test/*.jpg'), key=lambda f: int(f.split('/')[-1][:-4]))
ims = [Image.open(f).convert('RGB') for f in fs[:50]]
for i in range(10): m.predict(ims[i % 50], threshold=0.5)
torch.cuda.synchronize(); t = time.perf_counter()
for i in range(200): m.predict(ims[i % 50], threshold=0.5)
torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 200
print(f'  GPU A6000: end-to-end {dt*1e3:.1f} ms/tile ({1/dt:.1f} FPS)', flush=True)
out = []
for k, f in enumerate(fs):
    d = m.predict(Image.open(f).convert('RGB'), threshold=0.001)
    for (x0, y0, x1, y1), s in zip(d.xyxy.tolist(), d.confidence.tolist()):
        out.append({'image_id': int(f.split('/')[-1][:-4]), 'bbox': [x0, y0, x1-x0, y1-y0], 'score': float(s), 'category_id': 1})
    if k == 19: print(f'  sanity: first 20 tiles -> {sum(1 for o in out if o["score"] > 0.5)} detections with score>0.5', flush=True)
json.dump(out, open('runs/rfdetr_medium_15662/test_predictions.json', 'w'))
print(f'saved {len(out)} predictions for {len(fs)} tiles', flush=True)
