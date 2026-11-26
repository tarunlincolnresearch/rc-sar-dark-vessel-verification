"""Reliability of detector confidence for ship presence (loose criterion, IoU >= 0.1) on clean (a) and near-duplicate (b)
test tiles. Points: score bins of width 0.1 with at least 10 detections; marker area grows with the number of
detections. ECE in the legend. CFAR scores are a monotone transform of a test statistic (reference only).
Reads runs/calib/calibration.json (written by code/calib.py)."""
import sys, json; sys.path.insert(0, 'code')
from pathlib import Path
import numpy as np
from paper_style import plt, DOUBLE, DET, DET_LABEL, OI, panel

R = json.load(open('runs/calib/calibration.json'))
key = lambda n: 'rfdetr' if 'rfdetr' in n else 'yolo11m' if 'yolo11m' in n else 'yolo11s' if 'yolo11s' in n else 'cfar'
fig, ax = plt.subplots(1, 2, figsize=(DOUBLE, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
for a, sn, let in zip(ax, ('clean', 'duplicate'), 'ab'):
    a.plot([0, 1], [0, 1], color=OI['grey'], lw=0.7, ls='--', zorder=1)
    a.axvline(0.7, color=OI['grey'], lw=0.5, ls=':', zorder=1)
    for name, r in R.items():
        k = key(name); b = [x for x in r[sn]['bins_loose'] if x['n'] >= 10]
        xs, ys, ns = (np.array([x[f] for x in b]) for f in ('score', 'precision', 'n'))
        a.plot(xs, ys, color=DET[k], lw=1.2, ls='--' if k == 'cfar' else '-', zorder=2,
               label=f'{DET_LABEL[k]} (ECE {r[sn]["ece_loose"]:.2f})')
        a.scatter(xs, ys, s=6 + 30 * np.sqrt(ns / ns.max()), color=DET[k], zorder=3, lw=0)
    a.set_xlim(0, 1); a.set_ylim(0, 1.03); a.set_xlabel('detector confidence')
    a.text(0.5, 1.02, f'{"clean" if sn == "clean" else "near-duplicate"} test tiles', transform=a.transAxes, ha='center', va='bottom', fontsize=8)
    a.legend(loc='lower right', fontsize=6.5); panel(a, let, x=-0.12 if let == 'a' else -0.04)
ax[0].set_ylabel('share of detections that are ships')
Path('runs/paper_figs').mkdir(parents=True, exist_ok=True)
fig.savefig('runs/paper_figs/fig_calibration.pdf', bbox_inches='tight'); fig.savefig('runs/paper_figs/fig_calibration.png', dpi=600, bbox_inches='tight')
print('-> runs/paper_figs/fig_calibration.pdf / .png')
