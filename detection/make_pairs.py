#!/usr/bin/env python3
"""Pairs of RCShip-1.0 test tiles: original SAR tile (left) and YOLO detections with confidence (right).

Detections come either from running a YOLO model (--weights) or from a saved COCO-style predictions
JSON (--preds). Writes one PNG per pair and one overview sheet with all pairs.
Usage (from the project root):
  python code/make_pairs.py --weights runs/yolo11s_mrecipe/weights/last.pt --out figures_pairs
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

IMG = Path('data/yolo_provided/images/test'); LBL = Path('data/yolo_provided/labels/test')
PR_C, GT_C, TP_C, FP_C, MISS_C = '#ff9100', '#00e676', '#00e676', '#ff1744', '#ffd600'


def gt_boxes(stem, W, H):
    lp = LBL / f'{stem}.txt'; b = []
    if lp.exists():
        for l in lp.read_text().splitlines():
            r = l.split()
            if len(r) >= 5:
                cx, cy, w, h = float(r[1]) * W, float(r[2]) * H, float(r[3]) * W, float(r[4]) * H
                b.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return np.array(b, float).reshape(-1, 4)


def preds_from_json(path, conf):
    P = defaultdict(list)
    for d in json.load(open(path)):
        if d['score'] >= conf:
            x, y, w, h = d['bbox']; P[str(int(d['image_id']))].append([x, y, x + w, y + h, d['score']])
    return P


def preds_from_model(weights, stems, conf, device):
    from ultralytics import YOLO
    m = YOLO(weights); P = {}
    for s in stems:
        r = m.predict(str(IMG / f'{s}.jpg'), imgsz=1024, conf=conf, device=device, verbose=False)[0]
        b = r.boxes
        P[s] = [list(map(float, xy)) + [float(c)] for xy, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy())]
    return P


def show(ax, im, title):
    ax.imshow(im, cmap='gray', vmin=0, vmax=1, interpolation='lanczos'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=8, pad=2)


def iou(a, b):
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def match(P, G, thr):
    """Greedy matching in score order: is_tp per prediction, IoU per prediction, matched flag per ground-truth box."""
    P = np.array(P, float).reshape(-1, 5); tp = np.zeros(len(P), bool); pi = np.zeros(len(P)); mg = np.zeros(len(G), bool)
    if len(P) and len(G):
        M = iou(P[:, :4], G)
        for i in np.argsort(-P[:, 4]):
            o = np.where(mg, -1, M[i]); j = int(np.argmax(o))
            if o[j] >= thr:
                tp[i] = mg[j] = True; pi[i] = M[i, j]
    return tp, pi, mg


def draw(ax, G, P, show_gt, validate=False, thr=0.5):
    """Plain mode: predictions in orange. Validate mode: correct detections green, false alarms red, missed ships yellow dashed."""
    if validate:
        tp, pi, mg = match(P, G, thr)
        for g, ok in zip(G, mg):   # ground truth: cyan dashed if detected, yellow dashed if missed
            ax.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False,
                                   ec='#00e5ff' if ok else MISS_C, lw=1.2 if ok else 1.6, ls=(0, (3, 2)), zorder=3))
        for p, ok, v in zip(P, tp, pi):
            c = TP_C if ok else FP_C
            ax.add_patch(Rectangle((p[0], p[1]), p[2] - p[0], p[3] - p[1], fill=False, ec=c, lw=1.6))
            lab = f'{p[4]:.2f} | IoU {v:.2f}' if ok else f'{p[4]:.2f} | FA'
            ax.text(p[0] + 4, max(p[1], 0) + 4, lab, fontsize=6.5, va='top', ha='left', color='black',
                    bbox=dict(boxstyle='square,pad=0.15', fc=c, ec='none'))
        return int(tp.sum()), int((~tp).sum()), int((~mg).sum())
    if show_gt:
        for g in G:
            ax.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False, ec=GT_C, lw=1.0, ls=(0, (3, 2))))
    for p in sorted(P, key=lambda r: r[4]):
        ax.add_patch(Rectangle((p[0], p[1]), p[2] - p[0], p[3] - p[1], fill=False, ec=PR_C, lw=1.6))
        ax.text(p[0] + 4, max(p[1], 0) + 4, f'{p[4]:.2f}', fontsize=7, va='top', ha='left', color='black',
                bbox=dict(boxstyle='square,pad=0.15', fc=PR_C, ec='none'))
    return None


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--weights', help='YOLO weights (.pt) to run on the selected tiles')
    src.add_argument('--preds', help='saved COCO-style predictions JSON')
    ap.add_argument('--model-name', default='YOLO11s'); ap.add_argument('--conf', type=float, default=0.35)
    ap.add_argument('--n', type=int, default=10); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tiles', nargs='*', help='explicit tile numbers instead of a random choice')
    ap.add_argument('--show-gt', action='store_true', help='also draw ground truth (dashed green) on the right image')
    ap.add_argument('--no-stretch', action='store_true', help='show raw grey values instead of a 1-99.7%% stretch')
    ap.add_argument('--validate', action='store_true', help='colour detections by correctness against ground truth')
    ap.add_argument('--iou', type=float, default=0.5, help='IoU needed for a detection to count as correct (validate mode)')
    ap.add_argument('--good', action='store_true',
                    help='pick only fully correct tiles: every ship detected, no false alarm, every IoU >= --min-iou')
    ap.add_argument('--min-iou', type=float, default=0.7, help='minimum IoU of every detection in --good mode')
    ap.add_argument('--min-ships', type=int, default=1, help='minimum ships per tile in --good mode')
    ap.add_argument('--device', default='0'); ap.add_argument('--out', default='figures_pairs')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)

    with_ships = sorted((p.stem for p in LBL.glob('*.txt') if p.read_text().strip()), key=int)
    if a.good:
        # scan test tiles in random order and keep the first n where the detector is fully correct
        order = np.random.default_rng(a.seed).permutation(with_ships).tolist()
        P = {} if a.weights else preds_from_json(a.preds, a.conf); stems = []; scanned = 0
        for s in order:
            W, H = Image.open(IMG / f'{s}.jpg').size; G = gt_boxes(s, W, H)
            if len(G) < a.min_ships:
                continue
            if a.weights:
                P.update(preds_from_model(a.weights, [s], a.conf, a.device))
            scanned += 1
            tp, pi, mg = match(P.get(s, []), G, a.iou)
            if len(tp) and tp.all() and mg.all() and pi.min() >= a.min_iou:
                stems.append(s)
                if len(stems) == a.n:
                    break
        stems = sorted(stems, key=int)
        print(f'good mode: {len(stems)} fully correct tiles found after scanning {scanned} tiles', flush=True)
    else:
        stems = a.tiles or sorted(np.random.default_rng(a.seed).choice(with_ships, a.n, replace=False).tolist(), key=int)
        P = preds_from_model(a.weights, stems, a.conf, a.device) if a.weights else preds_from_json(a.preds, a.conf)

    pairs = []; tot = [0, 0, 0]
    for s in stems:
        raw = Image.open(IMG / f'{s}.jpg').convert('L'); W, H = raw.size
        im = np.asarray(raw, float) / 255.0
        if not a.no_stretch:
            lo, hi = np.percentile(im, [1, 99.7]); im = np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)
        G = gt_boxes(s, W, H); Ps = P.get(s, [])
        pairs.append((s, im, G, Ps))
        fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.6))
        show(ax[0], im, f'Tile {s}: SAR (range-compressed)')
        show(ax[1], im, f'{a.model_name} detections (conf $\\geq${a.conf:.2f}): {len(Ps)}')
        res = draw(ax[1], G, Ps, a.show_gt, a.validate, a.iou)
        if res:
            ax[1].set_title(f'{a.model_name} (conf $\\geq${a.conf:.2f}): correct {res[0]}, false alarms {res[1]}, missed {res[2]}', fontsize=8, pad=2)
            tot = [t + r for t, r in zip(tot, res)]
        fig.tight_layout(pad=0.3); fig.savefig(out / f'pair_{s}.png', dpi=250); plt.close(fig)
        print(f'tile {s}: {len(G)} ships, {len(Ps)} detections -> {out}/pair_{s}.png', flush=True)

    rows = (len(pairs) + 1) // 2
    fig, axes = plt.subplots(rows, 4, figsize=(13.6, 3.5 * rows))
    axes = np.atleast_2d(axes)
    for k, (s, im, G, Ps) in enumerate(pairs):
        r, c = divmod(k, 2)
        show(axes[r, 2 * c], im, f'Tile {s}: SAR')
        show(axes[r, 2 * c + 1], im, f'{a.model_name}: {len(Ps)} detections')
        draw(axes[r, 2 * c + 1], G, Ps, a.show_gt, a.validate, a.iou)
    for ax in axes.ravel()[2 * len(pairs):]:
        ax.axis('off')
    fig.tight_layout(pad=0.4); fig.savefig(out / 'pairs_overview.png', dpi=200); fig.savefig(out / 'pairs_overview.pdf')
    print('overview ->', out / 'pairs_overview.png')
    if a.validate:
        n = tot[0] + tot[2]
        print(f'TOTAL over {len(pairs)} tiles at conf>={a.conf}, IoU>={a.iou}: correct {tot[0]}, false alarms {tot[1]}, missed {tot[2]}'
              f' | precision {tot[0] / max(tot[0] + tot[1], 1):.2f}, recall {tot[0] / max(n, 1):.2f}')


if __name__ == '__main__':
    main()
