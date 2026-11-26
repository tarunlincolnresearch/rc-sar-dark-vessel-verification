#!/usr/bin/env python3
"""Detection by ship size, and bootstrap confidence intervals for the error models (journal extension).

For every ground-truth ship on the RCShip-1.0 test split: box width (range, px and m), height (azimuth, px),
contrast against flanking columns (box rows averaged into a range profile; box columns vs 2 widths each
side), and, for each detector, the score of the detection matched to it (greedy in score order, IoU >= 0.1,
as in errmodel_v2.py; empty if missed). Because greedy matching in score order is threshold-consistent, a
ship is detected at threshold c exactly when its matched score is >= c, so P_d by size can be read off at
any threshold (including the stricter alert thresholds of the dual-threshold scheme).
Also: bootstrap (tiles resampled with replacement, 2,000 times) 95% intervals for the loose error model at
each detector's F1-optimal threshold: P_d and lambda (false alarms per km^2, duplicates excluded).
Outputs: <out>/gt_hits.csv (one row per ship), <out>/size_summary.json; a summary is printed.
Usage: python code/size_hits.py NAME=preds.json [...] --errmodels runs/errmodel_v2/errmodels.json [...] --out runs/size
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from errmodel_v2 import IMG, PX_RANGE_M, TILE_KM2, greedy, iou_matrix, load_gt, load_preds  # noqa: E402

MIN_CONF = 0.05


def contrast(img, cx, cy, w, h):
    H, W = img.shape
    y0, y1 = int(max(cy - h / 2, 0)), int(min(cy + h / 2, H)); x0, x1 = int(max(cx - w / 2, 0)), int(min(cx + w / 2, W))
    if y1 - y0 < 4 or x1 - x0 < 2:
        return np.nan
    p = img[y0:y1].astype(float).mean(0); ww = x1 - x0
    fl = np.r_[p[max(x0 - 2 * ww, 0):x0], p[x1:min(x1 + 2 * ww, W)]]
    return float(p[x0:x1].mean() / max(fl.mean(), 1e-6)) if len(fl) >= 5 else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('items', nargs='+')
    ap.add_argument('--errmodels', nargs='*', default=['runs/errmodel_v2/errmodels.json'])
    ap.add_argument('--out', default='runs/size'); ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--tiles', default=None, help='optional list of test tiles (e.g. data/clean_test_strict.txt)')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f1c = {}
    for f in a.errmodels:
        if Path(f).exists():
            f1c.update({k: v['f1_opt']['conf'] for k, v in json.load(open(f))['scores'].items()})
    gt = load_gt(); tiles = sorted(gt)
    if a.tiles:
        keep = {Path(l.strip()).stem for l in open(a.tiles) if l.strip()}; tiles = [t for t in tiles if t in keep]
    n_gt = sum(len(gt[t]) for t in tiles)
    rows = []
    for k in tiles:
        G = gt[k]
        if len(G) == 0:
            continue
        img = np.asarray(Image.open(IMG / f'{k}.jpg').convert('L'))
        for j, (cx, cy, w, h) in enumerate(G):
            rows.append(dict(tile=k, j=j, w_px=w, h_px=h, w_m=w * PX_RANGE_M, contrast=contrast(img, cx, cy, w, h)))
    T = pd.DataFrame(rows).set_index(['tile', 'j'])
    print(f'test tiles {len(tiles)} | ships {n_gt} | width p10/p50/p90 {np.percentile(T.w_m, [10, 50, 90]).round(0)} m | '
          f'contrast p10/p50/p90 {np.nanpercentile(T.contrast, [10, 50, 90]).round(3)}', flush=True)
    summary = dict(n_ships=n_gt, n_tiles=len(tiles), models={})
    rng = np.random.default_rng(0)
    for item in a.items:
        name, path = item.split('=', 1)
        if not Path(path).exists():
            print(f'{name}: MISSING {path}'); continue
        P = load_preds(path); c0 = f1c.get(name)
        sc = np.full(len(T), np.nan); idx = {key: i for i, key in enumerate(T.index)}
        per_tile = []                                       # (n_gt, hits@F1opt, false alarms@F1opt) per tile
        for k in tiles:
            G = gt[k]; Pk = P.get(k, np.zeros((0, 5))); Pk = Pk[Pk[:, 4] >= MIN_CONF]
            M = iou_matrix(Pk[:, :4], G); gi = greedy(M, 0.1)
            for i, j in enumerate(gi):
                if j >= 0:
                    sc[idx[(k, int(j))]] = Pk[i, 4]
            if c0 is not None:
                on = Pk[:, 4] >= c0
                overl = (M >= 0.1).any(1) if len(G) else np.zeros(len(Pk), bool)
                per_tile.append((len(G), int(((gi >= 0) & on).sum()), int((on & (gi < 0) & ~overl).sum())))
        T[name] = sc
        msum = dict(f1_conf=c0)
        if c0 is not None:
            pt = np.array(per_tile, float); nt = len(pt)
            pd_hat = pt[:, 1].sum() / pt[:, 0].sum(); lam_hat = pt[:, 2].sum() / nt / TILE_KM2
            bs = rng.integers(0, nt, (a.n_boot, nt)); s = pt[bs].sum(1)
            pd_b = s[:, 1] / s[:, 0]; lam_b = s[:, 2] / nt / TILE_KM2
            msum.update(pd=pd_hat, pd_ci=np.percentile(pd_b, [2.5, 97.5]).tolist(),
                        fa_per_km2=lam_hat, fa_ci=np.percentile(lam_b, [2.5, 97.5]).tolist(), n_fa=int(pt[:, 2].sum()))
            print(f'\n== {name}: F1-optimal conf {c0:.3f} | loose Pd {pd_hat:.3f} [{msum["pd_ci"][0]:.3f}, {msum["pd_ci"][1]:.3f}] | '
                  f'lambda {lam_hat:.5f} [{msum["fa_ci"][0]:.5f}, {msum["fa_ci"][1]:.5f}] /km2 ({msum["n_fa"]} false alarms)')
        for axis, col in (('width (range extent, m)', 'w_m'), ('contrast (box / flanks)', 'contrast')):
            q = np.nanpercentile(T[col], [0, 20, 40, 60, 80, 100]); b = np.clip(np.searchsorted(q, T[col], side='right') - 1, 0, 4)
            confs = sorted({round(c0, 3)} | {0.5, 0.6, 0.7, 0.8}) if c0 is not None else [0.5, 0.6, 0.7, 0.8]
            tab = []
            for bi in range(5):
                m = (b == bi) & T[col].notna().values
                tab.append(dict(lo=float(q[bi]), hi=float(q[bi + 1]), n=int(m.sum()),
                                pd={f'{c:.3f}': float(np.mean(np.nan_to_num(T[name].values[m], nan=-1) >= c)) for c in confs}))
            msum[col] = tab
            print(f'   P_d by {axis} quintile' + ''.join(f'   @{c:.2f}' for c in confs))
            for t in tab:
                print(f'     {t["lo"]:8.3f}-{t["hi"]:8.3f} (n={t["n"]:4d})' + ''.join(f'   {v:.3f}' for v in t['pd'].values()))
        summary['models'][name] = msum
    T.reset_index().to_csv(out / 'gt_hits.csv', index=False)
    json.dump(summary, open(out / 'size_summary.json', 'w'), indent=1)
    print(f'\n-> {out}/gt_hits.csv, {out}/size_summary.json')


if __name__ == '__main__':
    main()
