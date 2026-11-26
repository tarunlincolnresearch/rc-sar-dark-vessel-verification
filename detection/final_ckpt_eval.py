#!/usr/bin/env python3
"""Score test-split predictions of several checkpoints with ONE consistent procedure.

For each predictions JSON (COCO-style: image_id = tile number, bbox = [x, y, w, h] in pixels, score):
  * COCO-style AP50 / AP75 / AP50:95 (101-point interpolation), full test split and strict subset
  * F1-optimal operating point at IoU 0.5 (same confidence grid as the earlier analysis), with a
    1,000-sample tile bootstrap 95% CI for F1
  * per-axis median centre error of detections matched at IoU >= 0.1 at that operating point
  * the Stage 2 detector error model: Pd, false alarms per km^2, sigma_range_m, sigma_az_m
    (Sentinel-1 IW: 3.7 m ground range, 14.1 m azimuth per pixel; tile = 54.6 km^2; sigma = median/0.6745)
Usage: python code/final_ckpt_eval.py NAME=preds.json [NAME=preds.json ...] --out results.json
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

PX_RANGE_M, PX_AZ_M, TILE_KM2 = 3.7, 14.1, 54.6
D = Path('data/yolo_provided'); LBL = D / 'labels/test'; IMG = D / 'images/test'


def load_gt():
    first = next(iter(sorted(IMG.glob('*.jpg'))))
    W, H = Image.open(first).size
    gt = {}
    for ip in IMG.glob('*.jpg'):
        lp = LBL / (ip.stem + '.txt'); rows = []
        if lp.exists():
            rows = [l.split() for l in lp.read_text().splitlines() if l.strip()]
        b = [[float(r[1]) * W, float(r[2]) * H, float(r[3]) * W, float(r[4]) * H] for r in rows if len(r) >= 5]
        gt[ip.stem] = np.array(b, float).reshape(-1, 4)
    return gt


def load_list(p):
    p = Path(p)
    return {Path(l.strip()).stem for l in p.read_text().splitlines() if l.strip()} if p.exists() else None


def iou_matrix(P, G):                       # cx, cy, w, h
    if len(P) == 0 or len(G) == 0:
        return np.zeros((len(P), len(G)))
    px0, px1 = P[:, 0] - P[:, 2] / 2, P[:, 0] + P[:, 2] / 2; py0, py1 = P[:, 1] - P[:, 3] / 2, P[:, 1] + P[:, 3] / 2
    gx0, gx1 = G[:, 0] - G[:, 2] / 2, G[:, 0] + G[:, 2] / 2; gy0, gy1 = G[:, 1] - G[:, 3] / 2, G[:, 1] + G[:, 3] / 2
    iw = np.clip(np.minimum(px1[:, None], gx1[None]) - np.maximum(px0[:, None], gx0[None]), 0, None)
    ih = np.clip(np.minimum(py1[:, None], gy1[None]) - np.maximum(py0[:, None], gy0[None]), 0, None)
    inter = iw * ih
    return inter / (P[:, 2:3] * P[:, 3:4] + (G[:, 2] * G[:, 3])[None] - inter + 1e-9)


def greedy(Pk, Gk, thr):
    """Score-sorted greedy matching. Returns tp flags (in Pk order) and matched gt index."""
    tp = np.zeros(len(Pk), bool); gi = np.full(len(Pk), -1)
    if len(Pk) == 0 or len(Gk) == 0:
        return tp, gi
    M = iou_matrix(Pk[:, :4], Gk); used = np.zeros(len(Gk), bool)
    for i in np.argsort(-Pk[:, 4], kind='stable'):
        o = np.where(used, -1.0, M[i]); j = int(np.argmax(o))
        if o[j] >= thr:
            used[j] = True; tp[i] = True; gi[i] = j
    return tp, gi


def coco_ap(preds, gt, tiles, thr):
    sc, tps, n = [], [], 0
    for k in tiles:
        Gk = gt[k]; Pk = preds.get(k, np.zeros((0, 5))); n += len(Gk)
        if len(Pk):
            t, _ = greedy(Pk, Gk, thr); sc.append(Pk[:, 4]); tps.append(t)
    if not sc or n == 0:
        return 0.0
    s = np.concatenate(sc); t = np.concatenate(tps)[np.argsort(-s, kind='stable')]
    ctp = np.cumsum(t); rec = ctp / n; prec = ctp / np.arange(1, len(t) + 1)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    rs = np.linspace(0, 1, 101); idx = np.searchsorted(rec, rs, side='left')
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def operating_point(preds, gt, tiles, rng):
    best = None
    for c in np.arange(0.05, 0.9, 0.025):
        T = F = N = 0
        for k in tiles:
            Pk = preds.get(k, np.zeros((0, 5))); Pk = Pk[Pk[:, 4] >= c]; t, _ = greedy(Pk, gt[k], 0.5)
            T += t.sum(); F += len(Pk) - t.sum(); N += len(gt[k]) - t.sum()
        f1 = 2 * T / max(2 * T + F + N, 1)
        if best is None or f1 > best[0]:
            best = (f1, c)
    f1, c = best
    per, dx, dy = [], [], []
    for k in tiles:
        Pk = preds.get(k, np.zeros((0, 5))); Pk = Pk[Pk[:, 4] >= c]; Gk = gt[k]
        t, _ = greedy(Pk, Gk, 0.5); per.append((t.sum(), len(Pk) - t.sum(), len(Gk) - t.sum()))
        t1, g1 = greedy(Pk, Gk, 0.1)
        for i in np.nonzero(t1)[0]:
            dx.append(abs(Pk[i, 0] - Gk[g1[i], 0])); dy.append(abs(Pk[i, 1] - Gk[g1[i], 1]))
    a = np.array(per); T, F, N = a.sum(0)
    boots = []
    for _ in range(1000):
        s = a[rng.integers(0, len(a), len(a))].sum(0); boots.append(2 * s[0] / max(2 * s[0] + s[1] + s[2], 1))
    return dict(conf=float(c), P=float(T / max(T + F, 1)), R=float(T / max(T + N, 1)), F1=float(f1),
                F1_ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                FP=int(F), FP_per_tile=float(F / len(tiles)),
                med_dx_px=float(np.median(dx)) if dx else None, med_dy_px=float(np.median(dy)) if dy else None)


def load_preds(path):
    P = defaultdict(list)
    for d in json.load(open(path)):
        x, y, w, h = d['bbox']; P[str(int(d['image_id']))].append((x + w / 2, y + h / 2, w, h, d['score']))
    out = {}
    for k, v in P.items():
        v = np.array(v, float); out[k] = v[np.argsort(-v[:, 4])][:300]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('items', nargs='+'); ap.add_argument('--out', default='final_ckpt_results.json')
    a = ap.parse_args()
    gt = load_gt(); full = sorted(gt); strict = load_list('data/clean_test_strict.txt')
    strict = sorted(set(full) & strict) if strict else None
    print(f'test tiles {len(full)} | GT boxes {sum(len(v) for v in gt.values())} | strict tiles {len(strict) if strict else "n/a"}', flush=True)
    res, models = {}, {}
    hdr = f'{"model":24s} {"subset":6s} {"AP50":>6s} {"AP50:95":>8s} {"AP75":>6s} {"F1":>6s} {"95% CI":>15s} {"P":>6s} {"R":>6s} {"FP/tile":>7s} {"|dx|px":>6s} {"|dy|px":>6s}'
    print(hdr)
    for item in a.items:
        name, path = item.split('=', 1)
        if not Path(path).exists():
            print(f'{name:24s} MISSING {path}'); continue
        preds = load_preds(path); res[name] = {}
        for sub, tiles in (('full', full), ('strict', strict)):
            if not tiles:
                continue
            ap50 = coco_ap(preds, gt, tiles, 0.5); ap75 = coco_ap(preds, gt, tiles, 0.75)
            apm = float(np.mean([coco_ap(preds, gt, tiles, t) for t in np.arange(0.5, 0.96, 0.05)]))
            op = operating_point(preds, gt, tiles, np.random.default_rng(0))
            res[name][sub] = dict(AP50=ap50, AP75=ap75, AP50_95=apm, **op)
            print(f'{name:24s} {sub:6s} {ap50:6.3f} {apm:8.3f} {ap75:6.3f} {op["F1"]:6.3f} '
                  f'[{op["F1_ci"][0]:.3f},{op["F1_ci"][1]:.3f}] {op["P"]:6.3f} {op["R"]:6.3f} {op["FP_per_tile"]:7.3f} '
                  f'{op["med_dx_px"]:6.1f} {op["med_dy_px"]:6.1f}', flush=True)
        f = res[name]['full']
        models[name] = dict(pd=round(f['R'], 3), fa_per_km2=round(f['FP_per_tile'] / TILE_KM2, 5),
                            sigma_range_m=round(f['med_dx_px'] * PX_RANGE_M / 0.6745, 1),
                            sigma_az_m=round(f['med_dy_px'] * PX_AZ_M / 0.6745, 1))
    json.dump(dict(scores=res, error_models=models), open(a.out, 'w'), indent=1)
    print('\n=== Stage 2 detector error models (full test split) ===')
    for k, v in models.items():
        print(f'{k:24s} {v}')
    print(f'-> {a.out}')


if __name__ == '__main__':
    main()
