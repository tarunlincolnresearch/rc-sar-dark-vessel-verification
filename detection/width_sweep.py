import json, contextlib, io, numpy as np
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
S = 1024; Y = Path('data/yolo_provided/labels')
print('=== GT box size by split (pixels) ===')
print(f"{'split':<7}{'boxes':>7}{'w p25':>7}{'w p50':>7}{'w p75':>7}{'h p50':>7}{'w=0':>6}")
for s in ('train', 'val', 'test'):
    B = np.array([[float(f[3])*S, float(f[4])*S] for lp in (Y/s).glob('*.txt') for f in (l.split() for l in lp.read_text().splitlines()) if len(f) >= 5])
    print(f"{s:<7}{len(B):7d}{np.percentile(B[:,0],25):7.1f}{np.median(B[:,0]):7.1f}{np.percentile(B[:,0],75):7.1f}{np.median(B[:,1]):7.1f}{int((B[:,0]<1).sum()):6d}")
imgs, anns, aid = [], [], 0
for lp in sorted((Y/'test').glob('*.txt'), key=lambda p: int(p.stem)):
    iid = int(lp.stem); imgs.append({'id': iid, 'width': S, 'height': S})
    for f in (l.split() for l in lp.read_text().splitlines()):
        if len(f) >= 5:
            cx, cy, w, h = (float(v)*S for v in f[1:5]); aid += 1
            anns.append({'id': aid, 'image_id': iid, 'category_id': 1, 'bbox': [cx-w/2, cy-h/2, w, h], 'area': w*h, 'iscrowd': 0})
gt = COCO(); gt.dataset = {'images': imgs, 'annotations': anns, 'categories': [{'id': 1, 'name': 'ship'}]}
with contextlib.redirect_stdout(io.StringIO()): gt.createIndex()
allids = [i['id'] for i in imgs]; keep = {int(x) for x in Path('data/clean_test_strict.txt').read_text().split()}
subsets = {'full': allids, 'strict': [i for i in allids if i in keep]}
models = {'YOLO11s': 'runs/eval_test/predictions.json', 'YOLO11m last': 'v2/runs/v2_15729_test_last/predictions.json'}
print(f"\n=== width rescale sweep (height unchanged) ===\n{'model':<14}{'subset':<8}{'w x':>6}{'AP50':>7}{'AP50:95':>9}{'AP75':>7}")
for name, pf in models.items():
    P0 = json.load(open(pf))
    for fx in (0.80, 0.85, 0.90, 0.95, 1.00, 1.05):
        P = []
        for d in P0:
            x, y, w, h = d['bbox']; nw = w*fx
            P.append({'image_id': int(d['image_id']), 'category_id': 1, 'score': d['score'], 'bbox': [x+(w-nw)/2, y, nw, h]})
        with contextlib.redirect_stdout(io.StringIO()): dt = gt.loadRes(P)
        for sn, ids in subsets.items():
            E = COCOeval(gt, dt, 'bbox'); E.params.imgIds = ids; E.params.maxDets = [1, 10, 300]
            with contextlib.redirect_stdout(io.StringIO()): E.evaluate(); E.accumulate()
            A = E.eval['precision'][:, :, 0, 0, -1]
            m = lambda a: a[a > -1].mean()
            print(f'{name:<14}{sn:<8}{fx:6.2f}{m(A[0]):7.3f}{m(A):9.3f}{m(A[5]):7.3f}')
