import json, sys, contextlib, io, numpy as np
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
S = 1024; L = Path('data/yolo_provided/labels/test'); imgs, anns, aid = [], [], 0
for lp in sorted(L.glob('*.txt'), key=lambda p: int(p.stem)):
    iid = int(lp.stem); imgs.append({'id': iid, 'width': S, 'height': S})
    for f in (l.split() for l in lp.read_text().splitlines()):
        if len(f) >= 5:
            cx, cy, w, h = (float(v)*S for v in f[1:5]); aid += 1
            anns.append({'id': aid, 'image_id': iid, 'category_id': 1, 'bbox': [cx-w/2, cy-h/2, w, h], 'area': w*h, 'iscrowd': 0})
gt = COCO(); gt.dataset = {'images': imgs, 'annotations': anns, 'categories': [{'id': 1, 'name': 'ship'}]}
with contextlib.redirect_stdout(io.StringIO()): gt.createIndex()
allids = [i['id'] for i in imgs]; keep = {int(x) for x in Path('data/clean_test_strict.txt').read_text().split()}
subsets = {'full': allids, 'strict': [i for i in allids if i in keep]}
print(f"{'predictions':<55}{'subset':<8}{'AP50':>7}{'AP50:95':>9}{'AP75':>7}{'F1max':>7}")
for pf in sys.argv[1:]:
    P = json.load(open(pf))
    for d in P: d['category_id'] = 1; d['image_id'] = int(d['image_id'])
    with contextlib.redirect_stdout(io.StringIO()): dt = gt.loadRes(P)
    for sn, ids in subsets.items():
        E = COCOeval(gt, dt, 'bbox'); E.params.imgIds = ids; E.params.maxDets = [1, 10, 300]
        with contextlib.redirect_stdout(io.StringIO()): E.evaluate(); E.accumulate()
        A = E.eval['precision'][:, :, 0, 0, -1]; m = lambda a: a[a > -1].mean()
        p = A[0]; r = np.linspace(0, 1, 101); f1 = np.where(p > -1, 2*p*r/(p+r+1e-9), 0).max()
        print(f'{pf[-55:]:<55}{sn:<8}{m(A[0]):7.3f}{m(A):9.3f}{m(A[5]):7.3f}{f1:7.3f}')
