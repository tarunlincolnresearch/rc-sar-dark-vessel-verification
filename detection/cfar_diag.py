#!/usr/bin/env python3
"""Diagnostic figure for the CFAR baseline: test tiles with ground truth (cyan) and the top CFAR
detections (red), plus the tile's mean range profile with the ground-truth range extents shaded.
Usage: python code/cfar_diag.py --n 6 --out runs/cfar/diag
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfar_baseline import detect, read_labels, split_images  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=6); ap.add_argument('--seed', type=int, default=3)
ap.add_argument('--out', default='runs/cfar/diag'); ap.add_argument('--top', type=int, default=10)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open('runs/cfar/cfar_summary.json'))['selected']
te = split_images('test'); W, H = Image.open(te[0]).size; gt = read_labels('test', te, W, H)
with_ships = [p for p in te if len(gt[p.stem])]
rng = np.random.default_rng(a.seed)
for p in sorted(rng.choice(with_ships, a.n, replace=False)):
    img = np.asarray(Image.open(p).convert('L')); G = gt[p.stem]; dets = detect(img, cfg)[:a.top]
    fig, ax = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw=dict(width_ratios=[1, 1.2]))
    ax[0].imshow(img, cmap='gray', vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
    for cx, cy, w, h in G:
        ax[0].add_patch(mp.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, ec='cyan', lw=1.5, ls='--'))
    for cx, cy, w, h, z in dets:
        ax[0].add_patch(mp.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, ec='red', lw=1))
        ax[0].text(cx - w / 2, cy - h / 2 - 4, f'{z:.0f}', color='red', fontsize=7)
    ax[0].set_title(f'tile {p.stem}: GT cyan ({len(G)}), top-{a.top} CFAR red | stats min {img.min()} '
                    f'median {np.median(img):.0f} p99 {np.percentile(img, 99):.0f} max {img.max()}', fontsize=8)
    ax[1].plot(img.mean(0), lw=0.8, label='mean over all rows')
    for cx, cy, w, h in G:
        y0, y1 = int(max(cy - h / 2, 0)), int(min(cy + h / 2, H))
        ax[1].axvspan(cx - w / 2, cx + w / 2, color='cyan', alpha=0.3)
        ax[1].plot(img[y0:y1].mean(0), lw=0.8, alpha=0.8, label=f'mean over GT rows {y0}-{y1}')
    ax[1].set_xlabel('range (column)'); ax[1].legend(fontsize=7); ax[1].set_title('range profiles (GT range extents shaded)', fontsize=9)
    fig.tight_layout(); fig.savefig(out / f'diag_{p.stem}.png', dpi=110); plt.close(fig)
    print('wrote', out / f'diag_{p.stem}.png')
