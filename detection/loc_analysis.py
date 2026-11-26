import json, sys, numpy as np
from pathlib import Path
S = 1024; L = Path('data/yolo_provided/labels/test')
gt = {}
for lp in L.glob('*.txt'):
    b = [[float(f[1])*S, float(f[2])*S, float(f[3])*S, float(f[4])*S] for f in (l.split() for l in lp.read_text().splitlines()) if len(f) >= 5]
    gt[lp.stem] = np.array(b, float).reshape(-1, 4)
subsets = {'full': set(gt), 'strict': set(Path('data/clean_test_strict.txt').read_text().split()) & set(gt)}
edge = lambda g: (g[:,1]-g[:,3]/2 <= 1) | (g[:,1]+g[:,3]/2 >= S-1)
G = np.concatenate([v for v in gt.values() if len(v)])
print(f'GT {len(G)} boxes | median w(range) {np.median(G[:,2]):.0f}px  h(azimuth) {np.median(G[:,3]):.0f}px  '
      f'aspect h/w {np.median(G[:,3]/G[:,2]):.1f} | touching top/bottom tile edge: {edge(G).mean()*100:.1f}%')
iv = lambda a0,a1,b0,b1: np.clip(np.minimum(a1,b1)-np.maximum(a0,b0), 0, None)
def iou(b, g):
    i = iv(b[0]-b[2]/2,b[0]+b[2]/2,g[:,0]-g[:,2]/2,g[:,0]+g[:,2]/2)*iv(b[1]-b[3]/2,b[1]+b[3]/2,g[:,1]-g[:,3]/2,g[:,1]+g[:,3]/2)
    return i/(b[2]*b[3]+g[:,2]*g[:,3]-i+1e-9)
def iou1(c0,w0,c1,w1):
    return iv(c0-w0/2,c0+w0/2,c1-w1/2,c1+w1/2)/(np.maximum(c0+w0/2,c1+w1/2)-np.minimum(c0-w0/2,c1-w1/2)+1e-9)
def match(P, keys, c, thr):
    per, pairs = [], []
    for k in keys:
        g = gt[k]; p = sorted([x for x in P.get(k, []) if x[4] >= c], key=lambda x: -x[4]); used = np.zeros(len(g), bool); t = 0
        for b in p:
            if not len(g): break
            o = iou(np.array(b[:4]), g); o[used] = -1; j = int(o.argmax())
            if o[j] >= thr: used[j] = True; t += 1; pairs.append((b[:4], g[j]))
        per.append((t, len(p)-t, len(g)-t))
    return np.array(per), pairs
models = {'YOLO11s': 'runs/eval_test/predictions.json',
          'YOLO11m last': 'v2/runs/v2_15729_test_last/predictions.json',
          'YOLO11m last+TTA': 'v2/runs/v2_15729_test_last_tta/predictions.json',
          'RF-DETR M': 'runs/rfdetr_medium_15662/test_predictions.json'}
for name, pf in models.items():
    if not Path(pf).exists(): print(f'\n== {name}: no predictions yet'); continue
    P = {}
    for d in json.load(open(pf)):
        x, y, w, h = d['bbox']; P.setdefault(str(int(d['image_id'])), []).append((x+w/2, y+h/2, w, h, d['score']))
    for sn, ks in subsets.items():
        keys = sorted(ks)
        f1, c = max(((lambda T,F,N: (2*T/(2*T+F+N), cc))(*match(P, keys, cc, .5)[0].sum(0)) for cc in np.arange(.05, .9, .05)))
        per, _ = match(P, keys, c, .5); T, F, N = per.sum(0)
        rng = np.random.default_rng(0); bs = []
        for _ in range(1000):
            s = per[rng.integers(0, len(per), len(per))].sum(0); bs.append(2*s[0]/(2*s[0]+s[1]+s[2]))
        _, pr = match(P, keys, c, .1)
        b = np.array([x for x, _ in pr]); g = np.array([y for _, y in pr])
        full = np.array([iou(bb, gg[None])[0] for bb, gg in zip(b, g)])
        ix = iou1(b[:,0], b[:,2], g[:,0], g[:,2]); iy = iou1(b[:,1], b[:,3], g[:,1], g[:,3])
        fail = full < .5; e = edge(g)
        print(f'\n== {name} | {sn} ({len(keys)} tiles) | conf*={c:.2f}')
        print(f'  P={T/(T+F):.3f} R={T/(T+N):.3f} F1={f1:.3f}  95% CI [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}]')
        print(f'  hits at IoU>=0.1: {len(pr)} | fail IoU 0.5: {fail.sum()} ({fail.mean()*100:.1f}%)')
        print(f'  among failures: range(x) 1-D IoU>=0.5: {(ix[fail]>=.5).mean()*100:.1f}% | azimuth(y) 1-D IoU>=0.5: {(iy[fail]>=.5).mean()*100:.1f}%')
        print(f'  median 1-D IoU  range {np.median(ix):.3f}  azimuth {np.median(iy):.3f}')
        print(f'  median |centre err|  range {np.median(abs(b[:,0]-g[:,0])):.1f}px  azimuth {np.median(abs(b[:,1]-g[:,1])):.1f}px')
        print(f'  median size ratio pred/gt  width(range) {np.median(b[:,2]/g[:,2]):.2f}  height(azimuth) {np.median(b[:,3]/g[:,3]):.2f}')
        print(f'  edge-truncated GT: {e.mean()*100:.1f}% of hits | IoU<0.5 rate: edge {fail[e].mean()*100:.1f}%  vs  interior {fail[~e].mean()*100:.1f}%')
