#!/usr/bin/env python3
"""Detector error models for Stage 2, re-derived, plus an operating-point sweep (journal extension).

For each predictions JSON (COCO style: image_id = tile number, bbox = [x, y, w, h], score) on the RCShip-1.0
test split, detections are matched to ground truth ONCE, greedily in score order, at two criteria:
  * strict : IoU >= 0.5  (as in the VISAPP paper)
  * loose  : IoU >= 0.1  (a detection that hits a ship with an imprecise box is a hit, not a false alarm)
Greedy matching in score order is threshold-consistent, so any confidence threshold is a prefix of this matching.

Outputs per model:
  * AP50 / AP75 / AP50:95 (threshold-free, unchanged by the operating point)
  * 'paper'  error model: strict matching at the strict-F1-optimal threshold (reproduces Table 1)
  * 'loose'  error model: loose matching at the same threshold; duplicates (unmatched detections that still
              overlap a ship at IoU >= 0.1) are reported separately and excluded from lambda_loose
  * sweep    : for every threshold on the grid, strict P/R/F1 and the loose error model (Pd, lambda, sigmas)
Error models use the paper's conversion: 3.7 m (range) and 14.1 m (azimuth) per pixel, 54.6 km^2 per tile,
sigma = median |centre error| / 0.6745.
Usage: python code/errmodel_v2.py NAME=preds.json [NAME=preds.json ...] --out runs/errmodel_v2/errmodels.json
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

PX_RANGE_M, PX_AZ_M, TILE_KM2 = 3.7, 14.1, 54.6
D = Path('data/yolo_provided'); LBL = D / 'labels/test'; IMG = D / 'images/test'
GRID = np.round(np.arange(0.05, 0.9, 0.025), 3)          # same grid as final_ckpt_eval.py


def load_gt():
    W, H = Image.open(next(iter(sorted(IMG.glob('*.jpg'))))).size
    gt = {}
    for ip in IMG.glob('*.jpg'):
        lp = LBL / (ip.stem + '.txt'); rows = []
        if lp.exists():
            rows = [l.split() for l in lp.read_text().splitlines() if l.strip()]
        b = [[float(r[1]) * W, float(r[2]) * H, float(r[3]) * W, float(r[4]) * H] for r in rows if len(r) >= 5]
        gt[ip.stem] = np.array(b, float).reshape(-1, 4)
    return gt


def load_preds(path):
    P = defaultdict(list)
    for d in json.load(open(path)):
        x, y, w, h = d['bbox']; P[str(int(d['image_id']))].append((x + w / 2, y + h / 2, w, h, d['score']))
    out = {}
    for k, v in P.items():
        v = np.array(v, float); out[k] = v[np.argsort(-v[:, 4], kind='stable')][:300]
    return out


def iou_matrix(P, G):                                     # cx, cy, w, h
    if len(P) == 0 or len(G) == 0:
        return np.zeros((len(P), len(G)))
    px0, px1 = P[:, 0] - P[:, 2] / 2, P[:, 0] + P[:, 2] / 2; py0, py1 = P[:, 1] - P[:, 3] / 2, P[:, 1] + P[:, 3] / 2
    gx0, gx1 = G[:, 0] - G[:, 2] / 2, G[:, 0] + G[:, 2] / 2; gy0, gy1 = G[:, 1] - G[:, 3] / 2, G[:, 1] + G[:, 3] / 2
    iw = np.clip(np.minimum(px1[:, None], gx1[None]) - np.maximum(px0[:, None], gx0[None]), 0, None)
    ih = np.clip(np.minimum(py1[:, None], gy1[None]) - np.maximum(py0[:, None], gy0[None]), 0, None)
    inter = iw * ih
    return inter / (P[:, 2:3] * P[:, 3:4] + (G[:, 2] * G[:, 3])[None] - inter + 1e-9)


def greedy(M, thr):
    """Rows of M are in descending score order. Returns matched gt index per row (-1 = unmatched)."""
    gi = np.full(M.shape[0], -1); used = np.zeros(M.shape[1], bool)
    for i in range(M.shape[0]):
        if M.shape[1] == 0:
            break
        o = np.where(used, -1.0, M[i]); j = int(np.argmax(o))
        if o[j] >= thr:
            used[j] = True; gi[i] = j
    return gi


def match_all(preds, gt, tiles, min_conf):
    """One record per detection (score >= min_conf): score, strict hit, loose hit, duplicate, |dx|, |dy|."""
    rec = []
    for k in tiles:
        Pk = preds.get(k, np.zeros((0, 5))); Pk = Pk[Pk[:, 4] >= min_conf]; Gk = gt[k]
        M = iou_matrix(Pk[:, :4], Gk)
        gs, gl = greedy(M, 0.5), greedy(M, 0.1)
        overl = (M >= 0.1).any(1) if len(Gk) else np.zeros(len(Pk), bool)
        for i in range(len(Pk)):
            j = gl[i]
            dx = abs(Pk[i, 0] - Gk[j, 0]) if j >= 0 else np.nan; dy = abs(Pk[i, 1] - Gk[j, 1]) if j >= 0 else np.nan
            rec.append((Pk[i, 4], gs[i] >= 0, j >= 0, (j < 0) and overl[i], dx, dy))
    r = np.array(rec, float).reshape(-1, 6)
    return r[np.argsort(-r[:, 0], kind='stable')]


def coco_ap(preds, gt, tiles, thr):
    sc, tps, n = [], [], 0
    for k in tiles:
        Gk = gt[k]; Pk = preds.get(k, np.zeros((0, 5))); n += len(Gk)
        if len(Pk):
            sc.append(Pk[:, 4]); tps.append(greedy(iou_matrix(Pk[:, :4], Gk), thr) >= 0)
    if not sc or n == 0:
        return 0.0
    s = np.concatenate(sc); t = np.concatenate(tps)[np.argsort(-s, kind='stable')]
    ctp = np.cumsum(t); rec = ctp / n; prec = ctp / np.arange(1, len(t) + 1)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side='left')
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def operating_point(r, conf, n_gt, n_tiles):
    s = r[r[:, 0] >= conf]
    tp_s, tp_l, dup = int(s[:, 1].sum()), int(s[:, 2].sum()), int(s[:, 3].sum())
    fp_s, fa_l = len(s) - tp_s, len(s) - tp_l - dup
    P = tp_s / max(len(s), 1); R = tp_s / max(n_gt, 1); F1 = 2 * tp_s / max(len(s) + n_gt, 1)
    dx, dy = s[s[:, 2] == 1, 4], s[s[:, 2] == 1, 5]
    mdx = float(np.median(dx)) if len(dx) else float('nan'); mdy = float(np.median(dy)) if len(dy) else float('nan')
    return dict(conf=float(conf), n_det=len(s), P=P, R=R, F1=F1,
                paper=dict(pd=tp_s / n_gt, fa_per_km2=fp_s / n_tiles / TILE_KM2),
                loose=dict(pd=tp_l / n_gt, fa_per_km2=fa_l / n_tiles / TILE_KM2,
                           fa_per_km2_incl_dup=(fa_l + dup) / n_tiles / TILE_KM2, dup_per_tile=dup / n_tiles),
                sigma_range_m=mdx * PX_RANGE_M / 0.6745, sigma_az_m=mdy * PX_AZ_M / 0.6745,
                med_dx_px=mdx, med_dy_px=mdy)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('items', nargs='+')
    ap.add_argument('--out', default='runs/errmodel_v2/errmodels.json')
    ap.add_argument('--tiles', default=None, help='optional list of test tiles to score (e.g. data/clean_test_strict.txt)')
    a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    gt = load_gt(); tiles = sorted(gt)
    if a.tiles:
        keep = {Path(l.strip()).stem for l in open(a.tiles) if l.strip()}; tiles = [t for t in tiles if t in keep]
    n_gt = sum(len(gt[t]) for t in tiles); n_t = len(tiles)
    print(f'test tiles {n_t} | GT boxes {n_gt}', flush=True)
    res, em = {}, {}
    for item in a.items:
        name, path = item.split('=', 1)
        if not Path(path).exists():
            print(f'{name}: MISSING {path}', flush=True); continue
        preds = load_preds(path); r = match_all(preds, gt, tiles, GRID.min())
        aps = dict(AP50=coco_ap(preds, gt, tiles, 0.5), AP75=coco_ap(preds, gt, tiles, 0.75))
        sweep = [operating_point(r, c, n_gt, n_t) for c in GRID]
        best = max(sweep, key=lambda o: o['F1'])
        res[name] = dict(**aps, f1_opt=best, sweep=sweep)
        em[name] = dict(pd=round(best['paper']['pd'], 3), fa_per_km2=round(best['paper']['fa_per_km2'], 5),
                        sigma_range_m=round(best['sigma_range_m'], 1), sigma_az_m=round(best['sigma_az_m'], 1))
        em[name + '_loose'] = dict(pd=round(best['loose']['pd'], 3), fa_per_km2=round(best['loose']['fa_per_km2'], 5),
                                   sigma_range_m=round(best['sigma_range_m'], 1), sigma_az_m=round(best['sigma_az_m'], 1))
        for o in sweep:
            em[f'{name}_loose@{o["conf"]:.3f}'] = dict(pd=round(o['loose']['pd'], 3), fa_per_km2=round(o['loose']['fa_per_km2'], 5),
                                                     sigma_range_m=round(o['sigma_range_m'], 1), sigma_az_m=round(o['sigma_az_m'], 1))
        b = best
        print(f'\n== {name}: AP50 {aps["AP50"]:.3f}  AP75 {aps["AP75"]:.3f} | F1-opt conf {b["conf"]:.3f}  F1 {b["F1"]:.3f}  '
              f'P {b["P"]:.3f}  R {b["R"]:.3f}', flush=True)
        print(f'   paper error model : Pd {b["paper"]["pd"]:.3f}  lambda {b["paper"]["fa_per_km2"]:.5f}/km2  '
              f'sigma_rg {b["sigma_range_m"]:.1f} m  sigma_az {b["sigma_az_m"]:.1f} m')
        print(f'   loose error model : Pd {b["loose"]["pd"]:.3f}  lambda {b["loose"]["fa_per_km2"]:.5f}/km2  '
              f'(incl. duplicates {b["loose"]["fa_per_km2_incl_dup"]:.5f}; duplicates/tile {b["loose"]["dup_per_tile"]:.3f})')
        print('   sweep  conf   Pd_loose  lambda_loose  P_strict  R_strict')
        for o in sweep[::4]:
            print(f'          {o["conf"]:.3f}  {o["loose"]["pd"]:.3f}     {o["loose"]["fa_per_km2"]:.5f}       '
                  f'{o["P"]:.3f}     {o["R"]:.3f}')
    json.dump(dict(scores=res, error_models=em), open(a.out, 'w'), indent=1)
    print(f'\n-> {a.out}  ({len(em)} error models)')


if __name__ == '__main__':
    main()
