#!/usr/bin/env python3
"""Confidence calibration of the detectors (journal extension).
A detection counts as correct ("a real ship") if it overlaps a ground-truth ship at IoU >= 0.1 (loose criterion,
as in the Stage 2 error models; duplicates of a real ship are therefore correct), and as strictly correct if it is
matched one-to-one at IoU >= 0.5. For detections with score >= 0.05, scores are binned (width 0.1); per bin:
count, mean score, observed precision. ECE = sum_b n_b/N |precision_b - mean score_b|. Computed separately on
CLEAN test tiles (data/clean_test_strict.txt) and on the remaining (near-)DUPLICATE tiles, to show how memorised
tiles distort confidence. CFAR scores are a monotone rescaling of a CFAR statistic, not probabilities; included for
reference. Outputs: <out>/calibration.json, <out>/reliability.png.
Usage: python code/calib.py NAME=preds.json [...] --clean data/clean_test_strict.txt --out runs/calib
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from errmodel_v2 import greedy, iou_matrix, load_gt, load_preds  # noqa: E402

EDGES = np.r_[0.05, np.arange(0.1, 1.0001, 0.1)]


def records(P, gt, tiles):
    s, loose, strict = [], [], []
    for k in tiles:
        Pk = P.get(k, np.zeros((0, 5))); Pk = Pk[Pk[:, 4] >= 0.05]; G = gt[k]
        M = iou_matrix(Pk[:, :4], G)
        s.append(Pk[:, 4]); loose.append((M >= 0.1).any(1) if len(G) else np.zeros(len(Pk), bool))
        strict.append(greedy(M, 0.5) >= 0)
    return np.concatenate(s), np.concatenate(loose), np.concatenate(strict)


def reliability(s, y):
    b = np.clip(np.searchsorted(EDGES, s, side='right') - 1, 0, len(EDGES) - 2); rows = []; ece = 0.0
    for i in range(len(EDGES) - 1):
        m = b == i
        if m.any():
            rows.append(dict(lo=float(EDGES[i]), hi=float(EDGES[i + 1]), n=int(m.sum()), score=float(s[m].mean()), precision=float(y[m].mean())))
            ece += m.sum() / len(s) * abs(y[m].mean() - s[m].mean())
    return rows, float(ece)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('items', nargs='+')
    ap.add_argument('--clean', default='data/clean_test_strict.txt'); ap.add_argument('--out', default='runs/calib')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gt = load_gt(); keep = {Path(l.strip()).stem for l in open(a.clean) if l.strip()}
    sets = {'clean': [t for t in sorted(gt) if t in keep], 'duplicate': [t for t in sorted(gt) if t not in keep]}
    print(f'clean tiles {len(sets["clean"])} | duplicate tiles {len(sets["duplicate"])}')
    res = {}
    for item in a.items:
        name, path = item.split('=', 1)
        if not Path(path).exists():
            print(f'{name}: MISSING {path}'); continue
        P = load_preds(path); res[name] = {}
        for sn, tiles in sets.items():
            s, yl, ys = records(P, gt, tiles)
            rl, el = reliability(s, yl); rs, es = reliability(s, ys)
            hi = s >= 0.7
            res[name][sn] = dict(n=len(s), ece_loose=el, ece_strict=es, bins_loose=rl, bins_strict=rs,
                                 share_ge07=float(hi.mean()) if len(s) else float('nan'),
                                 precision_ge07=float(yl[hi].mean()) if hi.any() else float('nan'))
            print(f'{name:22s} {sn:9s} n={len(s):6d}  ECE loose {el:.3f}  strict {es:.3f} | share of detections >= 0.7: '
                  f'{res[name][sn]["share_ge07"]:.3f}, their precision {res[name][sn]["precision_ge07"]:.3f}', flush=True)
    json.dump(res, open(out / 'calibration.json', 'w'), indent=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for j, sn in enumerate(('clean', 'duplicate')):
        ax[j].plot([0, 1], [0, 1], color='0.6', lw=1, ls='--', label='perfect calibration')
        for name, r in res.items():
            b = [x for x in r[sn]['bins_loose'] if x['n'] >= 10]
            ax[j].plot([x['score'] for x in b], [x['precision'] for x in b], marker='o', ms=3, lw=1.4,
                       label=f'{name} (ECE {r[sn]["ece_loose"]:.2f})')
        ax[j].set_title(f'{sn} test tiles'); ax[j].set_xlabel('detector confidence'); ax[j].set_xlim(0, 1); ax[j].set_ylim(0, 1.02)
        ax[j].grid(alpha=0.3); ax[j].legend(fontsize=7, loc='lower right')
    ax[0].set_ylabel('share of detections that are real ships')
    fig.tight_layout(); fig.savefig(out / 'reliability.png', dpi=300)
    print(f'-> {out}/calibration.json, {out}/reliability.png')


if __name__ == '__main__':
    main()
