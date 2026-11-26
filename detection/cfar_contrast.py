#!/usr/bin/env python3
"""How much do ships stand out in amplitude on range-compressed tiles? For ground-truth boxes and for
same-size control boxes at random ship-free positions: the box rows are averaged into a range profile,
and the box columns are compared with flanking columns (2 box widths each side) -> brightness ratio and
z = (max inside - mean flank) / std flank. AUC = how well ship and control boxes separate by each measure."""
import numpy as np
from PIL import Image
from pathlib import Path
import sys
sys.path.insert(0, 'code')
from cfar_baseline import read_labels, split_images
rng = np.random.default_rng(0)
te = split_images('test'); W, H = Image.open(te[0]).size; gt = read_labels('test', te, W, H)
def meas(img, cx, cy, w, h, dom):
    x = np.log1p(img.astype(float)) if dom == 'log' else img.astype(float)
    y0, y1 = int(max(cy - h / 2, 0)), int(min(cy + h / 2, H)); x0, x1 = int(max(cx - w / 2, 0)), int(min(cx + w / 2, W))
    if y1 - y0 < 4 or x1 - x0 < 2: return None
    p = x[y0:y1].mean(0); ww = x1 - x0
    fl = np.r_[p[max(x0 - 2 * ww, 0):x0], p[x1:min(x1 + 2 * ww, W)]]
    if len(fl) < 5: return None
    return p[x0:x1].mean() / max(fl.mean(), 1e-6), (p[x0:x1].max() - fl.mean()) / max(fl.std(), 1e-6)
def auc(a, b):
    a, b = np.asarray(a), np.asarray(b); r = np.argsort(np.argsort(np.r_[a, b])) + 1
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
items = [(p, g) for p in te for g in gt[p.stem]]; sel = rng.choice(len(items), min(1000, len(items)), replace=False)
stats = {d: dict(ship=[], ctrl=[]) for d in ('lin', 'log')}; imstat = []
for i in sel:
    p, (cx, cy, w, h) = items[i]; img = np.asarray(Image.open(p).convert('L')); G = gt[p.stem]
    imstat.append((img.min(), np.median(img), np.percentile(img, 99), img.max()))
    for _ in range(20):                                   # control box: same size, no overlap with any ship in range
        ccx, ccy = rng.uniform(w / 2, W - w / 2), rng.uniform(h / 2, H - h / 2)
        if all(abs(ccx - g[0]) > (w + g[2]) / 2 + w for g in G): break
    else: continue
    for d in ('lin', 'log'):
        a, b = meas(img, cx, cy, w, h, d), meas(img, ccx, ccy, w, h, d)
        if a and b: stats[d]['ship'].append(a); stats[d]['ctrl'].append(b)
im = np.array(imstat); print(f'tile pixel stats (median over tiles): min {np.median(im[:,0]):.0f}  median {np.median(im[:,1]):.0f}  '
                             f'p99 {np.median(im[:,2]):.0f}  max {np.median(im[:,3]):.0f}')
for d in ('lin', 'log'):
    s, c = np.array(stats[d]['ship']), np.array(stats[d]['ctrl'])
    print(f'\n[{d}] {len(s)} ship boxes vs {len(c)} control boxes')
    for j, nm in enumerate(('brightness ratio (box / flanks)', 'z-score (peak vs flanks)')):
        q = lambda v: '  '.join(f'{x:6.2f}' for x in np.percentile(v, [10, 25, 50, 75, 90]))
        print(f'  {nm}\n     ships    p10-p90: {q(s[:, j])}\n     controls p10-p90: {q(c[:, j])}\n     AUC ship vs control: {auc(s[:, j], c[:, j]):.3f}')
    print(f'  share of ships with z >= 3: {np.mean(s[:, 1] >= 3):.2f}   controls: {np.mean(c[:, 1] >= 3):.2f}')
