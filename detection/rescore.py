import json, contextlib, io, numpy as np
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
S = 1024; L = Path('data/yolo_provided/labels/test')
imgs, anns, aid = [], [], 0
for lp in sorted(L.glob('*.txt'), key=lambda p: int(p.stem)):
    iid = int(lp.stem); imgs.append({'id': iid, 'width': S, 'height': S, 'file_name': lp.stem + '.jpg'})
    for f in (l.split() for l in lp.read_text().splitlines()):
        if len(f) >= 5:
            cx, cy, w, h = (float(v) * S for v in f[1:5]); aid += 1
            anns.append({'id': aid, 'image_id': iid, 'category_id': 1, 'bbox': [cx-w/2, cy-h/2, w, h], 'area': w*h, 'iscrowd': 0})
gt = COCO(); gt.dataset = {'images': imgs, 'annotations': anns, 'categories': [{'id': 1, 'name': 'ship'}]}
with contextlib.redirect_stdout(io.StringIO()): gt.createIndex()
allids = [i['id'] for i in imgs]
subsets = {'full': allids}
for n in ('lenient', 'strict'):
    keep = {int(x) for x in Path(f'data/clean_test_{n}.txt').read_text().split()}
    subsets[n] = [i for i in allids if i in keep]
print('subset sizes:', {k: (len(v), sum(1 for a in anns if a['image_id'] in set(v))) for k, v in subsets.items()})
models = {
 'YOLO11s':            'runs/eval_test/predictions.json',
 'YOLO11m best':       'v2/runs/v2_15729_test_best/predictions.json',
 'YOLO11m best+TTA':   'v2/runs/v2_15729_test_best_tta/predictions.json',
 'YOLO11m last':       'v2/runs/v2_15729_test_last/predictions.json',
 'YOLO11m last+TTA':   'v2/runs/v2_15729_test_last_tta/predictions.json',
 'RF-DETR M':          'runs/rfdetr_medium_15662/test_predictions.json',
}
print(f"\n{'model':<18}{'subset':<9}{'AP50':>7}{'AP50:95':>9}{'AP75':>7}{'F1max':>7}{'P@F1':>7}{'R@F1':>7}")
for name, pf in models.items():
    if not Path(pf).exists(): print(f'{name:<18}(no predictions yet: {pf})'); continue
    P = json.load(open(pf))
    for d in P: d['category_id'] = 1; d['image_id'] = int(d['image_id'])
    with contextlib.redirect_stdout(io.StringIO()): dt = gt.loadRes(P)
    for sn, ids in subsets.items():
        E = COCOeval(gt, dt, 'bbox'); E.params.imgIds = ids; E.params.maxDets = [1, 10, 300]
        with contextlib.redirect_stdout(io.StringIO()): E.evaluate(); E.accumulate(); E.summarize()
        A = E.eval['precision'][:, :, 0, 0, -1]; ap = A[A > -1].mean()
        p = E.eval['precision'][0, :, 0, 0, -1]; r = np.linspace(0, 1, 101); ok = p > -1
        f1 = np.where(ok, 2*p*r/(p+r+1e-9), 0); k = f1.argmax()
        print(f'{name:<18}{sn:<9}{E.stats[1]:7.3f}{ap:9.3f}{E.stats[2]:7.3f}{f1[k]:7.3f}{p[k]:7.3f}{r[k]:7.3f}')
