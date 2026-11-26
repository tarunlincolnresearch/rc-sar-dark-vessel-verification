#!/usr/bin/env python3
"""Stage-by-stage diagnostic of the CFAR baseline on test tiles with ships.
For two ways of turning a CFAR range profile into boxes:
  interval : one box per contiguous run of z >= 3 (current detector)
  peak     : one box per local maximum of z (>= 3, at least G cells apart); box width = the contiguous
             region around the peak where z >= peak / 2
it reports, before and after suppression: box widths, and the share of ground-truth ships whose best
overlapping box reaches IoU >= 0.1 / 0.5; plus AP50 on these tiles.
Usage: python code/cfar_stage_diag.py [--n 300]
"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfar_baseline import Z0, nms, range_cfar, read_labels, split_images  # noqa: E402
from errmodel_v2 import coco_ap, iou_matrix  # noqa: E402


def boxes(img, heights, G, N, mode, dom='lin'):
    x = img.astype(np.float64)
    if dom == 'log':
        x = np.log1p(x)
    H = x.shape[0]; cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0)]); out = []
    for h in heights:
        h = int(min(h, H)); st = max(h // 8, 8)
        starts = list(range(0, H - h + 1, st))
        if starts[-1] + h < H:
            starts.append(H - h)
        for y0 in starts:
            z = range_cfar((cs[y0 + h] - cs[y0]) / h, G, N)
            if mode == 'interval':
                lab, _ = ndi.label(z >= Z0)
                for sl in ndi.find_objects(lab):
                    r0, r1 = sl[0].start, sl[0].stop
                    out.append(((r0 + r1) / 2, y0 + h / 2, r1 - r0, h, float(z[r0:r1].max())))
            else:
                pk = np.where((z >= Z0) & (z == ndi.maximum_filter1d(z, 2 * G + 1, mode='nearest')))[0]
                for c in pk:
                    half = z >= z[c] / 2; r0 = c; r1 = c + 1
                    while r0 > 0 and half[r0 - 1]: r0 -= 1
                    while r1 < len(z) and half[r1]: r1 += 1
                    out.append(((r0 + r1) / 2, y0 + h / 2, r1 - r0, h, float(z[c])))
    return np.array(out, float).reshape(-1, 5)


def cover(P, G):
    if len(G) == 0:
        return np.zeros(0)
    if len(P) == 0:
        return np.zeros(len(G))
    return iou_matrix(P[:, :4], G).max(0)


ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=300); a = ap.parse_args()
te = split_images('test'); W, H = Image.open(te[0]).size; gt = read_labels('test', te, W, H)
rng = np.random.default_rng(0); tiles = sorted(rng.choice([p for p in te if len(gt[p.stem])], a.n, replace=False))
imgs = {p.stem: np.asarray(Image.open(p).convert('L')) for p in tiles}; g = {k: gt[k] for k in imgs}
gw = np.concatenate([v[:, 2] for v in g.values()])
print(f'{len(tiles)} tiles, {len(gw)} ships | ship widths p10/p50/p90: {np.percentile(gw, [10, 50, 90]).round(0)}')
for dom in ('lin', 'log'):
    for mode in ('interval', 'peak'):
        for hs in ([449], [169, 449, 520]):
            raw = {k: boxes(im, hs, 40, 80, mode, dom) for k, im in imgs.items()}
            post = {k: nms(v) for k, v in raw.items()}
            cr = np.concatenate([cover(raw[k], g[k]) for k in imgs]); cp = np.concatenate([cover(post[k], g[k]) for k in imgs])
            wr = np.concatenate([v[:, 2] for v in raw.values() if len(v)]) if any(len(v) for v in raw.values()) else np.zeros(1)
            ap50 = coco_ap({k: v[np.argsort(-v[:, 4])] for k, v in post.items()}, g, list(g), 0.5)
            print(f'\n[{dom} {mode:8s} heights {hs}]  boxes/tile raw {np.mean([len(v) for v in raw.values()]):6.1f} '
                  f'after suppression {np.mean([len(v) for v in post.values()]):5.1f} | box widths p10/p50/p90 {np.percentile(wr, [10, 50, 90]).round(0)}')
            print(f'   ships covered  IoU>=0.1: raw {np.mean(cr >= 0.1):.2f}  after {np.mean(cp >= 0.1):.2f}   '
                  f'IoU>=0.5: raw {np.mean(cr >= 0.5):.2f}  after {np.mean(cp >= 0.5):.2f}   | AP50 {ap50:.3f}', flush=True)
