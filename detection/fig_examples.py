"""Example detections on clean test tiles (range-compressed Sentinel-1 amplitude, 1024 x 1024 px; azimuth vertical).
Rows: three clean tiles chosen automatically and reproducibly: (1) the first tile (by id) with one ship that every
detector hits, (2) the first tile with three or more ships, (3) the first tile where a deep detector misses a ship or
raises a false alarm. Columns: RF-DETR, YOLO11s, CFAR at their F1-optimal thresholds (0.475, 0.325, 0.475).
Dashed white: ground truth. Solid: detections (loose matching, IoU >= 0.1, decides hit / false alarm)."""
import sys, json; sys.path.insert(0, 'code')
from pathlib import Path
import numpy as np
from PIL import Image
from errmodel_v2 import load_gt, load_preds, iou_matrix, greedy, IMG
from paper_style import plt, DOUBLE, OI, panel
import matplotlib.patches as mpatches

DETS = [('RF-DETR', 'runs/final_ckpt/rfdetr_final.json', 0.475, OI['skyblue']),
        ('YOLO11s', 'runs/final_ckpt/yolo11s_mrecipe_final.json', 0.325, OI['orange']),
        ('CFAR', 'runs/cfar/cfar_test.json', 0.475, OI['yellow'])]
gt = load_gt(); keep = {Path(l.strip()).stem for l in open('data/clean_test_strict.txt') if l.strip()}
tiles = [t for t in sorted(gt, key=lambda s: int(s) if s.isdigit() else s) if t in keep]
P = {n: load_preds(p) for n, p, _, _ in DETS}
def dets(n, c, t):
    d = P[n].get(t, np.zeros((0, 5))); return d[d[:, 4] >= c]
def stats(t):                       # per detector: (ships hit, false alarms)
    out = {}
    for n, _, c, _ in DETS:
        d = dets(n, c, t); G = gt[t]; M = iou_matrix(d[:, :4], G); g = greedy(M, 0.1)
        ov = (M >= 0.1).any(1) if len(G) else np.zeros(len(d), bool)
        out[n] = (int((g >= 0).sum()), int(((g < 0) & ~ov).sum()))
    return out
pick = {}
for t in tiles:
    G = gt[t]; s = stats(t)
    if 'one' not in pick and len(G) == 1 and all(v[0] == 1 for v in s.values()): pick['one'] = t
    if 'many' not in pick and len(G) >= 3 and s['RF-DETR'][0] >= 2: pick['many'] = t
    if 'hard' not in pick and len(G) >= 1 and any(s[n][0] < len(G) or s[n][1] > 0 for n in ('RF-DETR', 'YOLO11s')): pick['hard'] = t
    if len(pick) == 3: break
rows = [pick['one'], pick['many'], pick['hard']]
print('chosen tiles:', rows, {t: (len(gt[t]), stats(t)) for t in rows})
fig, ax = plt.subplots(3, 3, figsize=(DOUBLE, DOUBLE * 1.04), gridspec_kw=dict(wspace=0.04, hspace=0.06))
for i, t in enumerate(rows):
    im = np.asarray(Image.open(IMG / f'{t}.jpg').convert('L'), float)
    lo, hi = np.percentile(im, [1, 99.7]); im = np.clip((im - lo) / max(hi - lo, 1), 0, 1)
    for j, (n, _, c, col) in enumerate(DETS):
        a = ax[i, j]; a.imshow(im, cmap='gray', vmin=0, vmax=1, interpolation='nearest', aspect='equal'); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values(): s.set_visible(True); s.set_linewidth(0.5)
        for cx, cy, w, h in gt[t]:
            a.add_patch(mpatches.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, ec='white', lw=0.9, ls=(0, (3, 2))))
        for cx, cy, w, h, sc in dets(n, c, t):
            a.add_patch(mpatches.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, ec=col, lw=1.1))
        hit, fa = stats(t)[n]
        a.text(0.03, 0.03, f'{hit}/{len(gt[t])} ships, {fa} false alarm{"s" if fa != 1 else ""}', transform=a.transAxes,
               color='white', fontsize=6, va='bottom', ha='left', bbox=dict(fc='black', ec='none', alpha=0.55, pad=1.2))
        if i == 0: a.set_title(n, fontsize=8, pad=3)
    ax[i, 0].set_ylabel(['single ship', 'several ships', 'missed ship or false alarm'][i], fontsize=7)
    panel(ax[i, 0], 'abc'[i], x=-0.16, y=0.92)
h = [mpatches.Patch(fill=False, ec='black', ls=(0, (3, 2)), label='ground truth')] + \
    [mpatches.Patch(fill=False, ec=col, lw=1.2, label=n) for n, _, _, col in DETS]
fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.045))
Path('runs/paper_figs').mkdir(parents=True, exist_ok=True)
fig.savefig('runs/paper_figs/fig_examples.pdf', dpi=300); fig.savefig('runs/paper_figs/fig_examples.png', dpi=600)
print('-> runs/paper_figs/fig_examples.pdf / .png')
