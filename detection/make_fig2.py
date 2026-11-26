#!/usr/bin/env python3
"""Readable qualitative figures for the paper (Fig. 2a random tiles, Fig. 2b tiles with most missed ships).
Same data and rules as before: RF-DETR final checkpoint, confidence >= 0.45, match at IoU >= 0.3.
Changes for readability: 2x2 tiles per panel (not many small ones), contrast stretch, thicker boxes,
larger text, missed ships drawn in red, colour key under each panel.
Usage: python code/make_fig2.py --preds runs/final_ckpt/rfdetr_final.json --out figures_v2
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

IMG = Path('data/yolo_provided/images/test'); LBL = Path('data/yolo_provided/labels/test')
GT_C, PR_C, MISS_C = '#00e676', '#ff9100', '#ff1744'


def load_gt():
    gt = {}
    for ip in sorted(IMG.glob('*.jpg')):
        W, H = Image.open(ip).size
        lp = LBL / (ip.stem + '.txt'); b = []
        if lp.exists():
            for l in lp.read_text().splitlines():
                r = l.split()
                if len(r) >= 5:
                    cx, cy, w, h = float(r[1]) * W, float(r[2]) * H, float(r[3]) * W, float(r[4]) * H
                    b.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        gt[ip.stem] = np.array(b, float).reshape(-1, 4)
    return gt


def load_preds(path, conf):
    P = defaultdict(list)
    for d in json.load(open(path)):
        if d['score'] >= conf:
            x, y, w, h = d['bbox']; P[str(int(d['image_id']))].append([x, y, x + w, y + h, d['score']])
    return {k: np.array(sorted(v, key=lambda r: -r[4]), float) for k, v in P.items()}


def iou(a, b):
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(P, G, thr):
    """Greedy matching in score order. Returns matched-pred mask, matched-gt mask, IoU of each match."""
    mp, mg, ious = np.zeros(len(P), bool), np.zeros(len(G), bool), []
    if len(P) and len(G):
        M = iou(P[:, :4], G)
        for i in range(len(P)):
            o = np.where(mg, -1, M[i]); j = int(np.argmax(o))
            if o[j] >= thr:
                mp[i] = mg[j] = True; ious.append(M[i, j])
    return mp, mg, ious


def panel(tiles, gt, preds, thr, out, ncol, nrow, width_in):
    fig, axes = plt.subplots(nrow, ncol, figsize=(width_in, width_in * nrow / ncol * 1.08))
    for ax, k in zip(np.atleast_1d(axes).ravel(), tiles):
        im = np.asarray(Image.open(IMG / f'{k}.jpg').convert('L'), float)
        lo, hi = np.percentile(im, [1, 99.7]); im = np.clip((im - lo) / max(hi - lo, 1), 0, 1)
        ax.imshow(im, cmap='gray', interpolation='lanczos')
        G = gt[k]; P = preds.get(k, np.zeros((0, 5)))
        mp, mg, ious = match(P, G, thr)
        for g, ok in zip(G, mg):
            ax.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False,
                                   ec=GT_C if ok else MISS_C, lw=1.6 if ok else 2.0))
        for p in P:
            ax.add_patch(Rectangle((p[0], p[1]), p[2] - p[0], p[3] - p[1], fill=False, ec=PR_C, lw=1.3, ls=(0, (4, 2))))
            ax.text(p[0] + 4, max(p[1], 0) + 4, f'{p[4]:.2f}', color='black', fontsize=6.5, va='top', ha='left',
                    bbox=dict(boxstyle='square,pad=0.15', fc=PR_C, ec='none'))
        miou = f'{np.mean(ious):.2f}' if ious else '--'
        ax.set_title(f'GT {len(G)} | det {len(P)} | mean IoU {miou}', fontsize=7, pad=2.5)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in np.atleast_1d(axes).ravel()[len(tiles):]:
        ax.axis('off')
    key = [Patch(fill=False, ec=GT_C, lw=1.6, label='detected ship'),
           Patch(fill=False, ec=MISS_C, lw=2.0, label='missed ship'),
           Patch(fill=False, ec=PR_C, lw=1.3, ls=(0, (4, 2)), label='prediction')]
    fig.legend(handles=key, loc='lower center', ncol=3, fontsize=7, frameon=False,
               handlelength=1.6, columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=1.0, rect=(0, 0.045, 1, 1))
    fig.savefig(out, dpi=300); fig.savefig(Path(out).with_suffix('.pdf')); plt.close(fig)
    print('wrote', out, '| tiles', tiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', default='runs/final_ckpt/rfdetr_final.json')
    ap.add_argument('--conf', type=float, default=0.45); ap.add_argument('--iou', type=float, default=0.3)
    ap.add_argument('--out', default='figures_v2'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ncol', type=int, default=2); ap.add_argument('--nrow', type=int, default=2)
    ap.add_argument('--width-in', type=float, default=3.4)   # one subfigure = half the text width
    a = ap.parse_args(); Path(a.out).mkdir(exist_ok=True)
    gt = load_gt(); preds = load_preds(a.preds, a.conf); n = a.ncol * a.nrow
    tot = defaultdict(int); miss = {}
    for k, G in gt.items():
        P = preds.get(k, np.zeros((0, 5))); mp, mg, _ = match(P, G, a.iou)
        miss[k] = int((~mg).sum()); tot['gt'] += len(G); tot['det'] += len(P)
        tot['tp'] += int(mg.sum()); tot['fp'] += int((~mp).sum())
    print(f"test split at conf>={a.conf}, IoU>={a.iou}: GT {tot['gt']} | det {tot['det']} | matched {tot['tp']} "
          f"({tot['tp'] / tot['gt']:.1%}) | missed {tot['gt'] - tot['tp']} | false pos {tot['fp']}")
    rng = np.random.default_rng(a.seed)
    with_ships = sorted(k for k in gt if len(gt[k]))
    rand = sorted(rng.choice(with_ships, n, replace=False).tolist(), key=int)
    worst = sorted(gt, key=lambda k: (-miss[k], -len(gt[k]), int(k)))[:n]
    panel(rand, gt, preds, a.iou, f'{a.out}/rfdetr_test_random.png', a.ncol, a.nrow, a.width_in)
    panel(worst, gt, preds, a.iou, f'{a.out}/rfdetr_test_missed.png', a.ncol, a.nrow, a.width_in)


if __name__ == '__main__':
    main()
