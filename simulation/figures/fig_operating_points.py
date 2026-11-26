"""Operating-point study: 19 deep detector versions x 7-8 thresholds (150 points), 15-min revisits, mean over 3 seeds.
(a) dark-vessel AP (online) against false-alarm density; (b) the same against AP50; (c) tracking IDF1 against F1.
Colour = detector family, ringed markers = each version's F1-optimal threshold. Spearman rho as in Table T1.
Reads results_v9/clean_test/points_all_runs.csv."""
import sys; sys.path.insert(0, 'paper_figs')
import json, os, numpy as np, pandas as pd
from scipy.stats import spearmanr
from paper_style import plt, DOUBLE, DET, DET_LABEL, OI, panel, save

DM = int(sys.argv[1]) if len(sys.argv) > 1 else 15
x = pd.read_csv('results_v9/clean_test/points_all_runs.csv')
x = x[(x.model != 'cfar') & (x.delta_min == DM)]
f1c = {}                                                  # F1-optimal threshold of each version (clean error models)
for f in ('errmodels_clean.json', 'errmodels_series_clean.json'):
    if os.path.exists(f):
        for k, v in json.load(open(f))['scores'].items(): f1c[k] = v['f1_opt']['conf']
x['f1opt'] = [int(abs(c - f1c.get(m, -9)) < 0.013) for m, c in zip(x.model, x.conf)]
g = x.groupby('name').agg(model=('model', 'first'), AP50=('AP50', 'first'), lam=('fa_per_km2', 'first'), F1=('F1', 'first'),
                          f1opt=('f1opt', 'max'), dark=('ipda_snap_c_AP', 'mean'), idf1=('idf1_IMM+AIS', 'mean')).reset_index()
fam = lambda m: 'rfdetr' if m.startswith('rfdetr') else ('yolo11m' if m.startswith('yolo11m') else 'yolo11s')
g['fam'] = g.model.map(fam)
print(f'{len(g)} operating points at {DM} min:', g.fam.value_counts().to_dict(), '| F1-optimal points:', int(g.f1opt.sum()))
fig, ax = plt.subplots(1, 3, figsize=(DOUBLE, 2.45), gridspec_kw=dict(wspace=0.34))
spec = [(ax[0], 'lam', 'dark', 'false-alarm density $\\lambda$ (km$^{-2}$)', 'dark-vessel AP', True, -1),
        (ax[1], 'AP50', 'dark', 'AP50 (clean test subset)', 'dark-vessel AP', False, 1),
        (ax[2], 'F1', 'idf1', 'detector F1 (IoU 0.5)', 'tracking IDF1', False, 1)]
for (a, xc, yc, xl, yl, logx, sgn), let in zip(spec, 'abc'):
    for f in ('rfdetr', 'yolo11m', 'yolo11s'):
        h = g[g.fam == f]
        a.scatter(h[xc], h[yc], s=9, color=DET[f], alpha=0.75, lw=0, label=DET_LABEL[f] + ' versions')
        o = h[h.f1opt == 1]
        a.scatter(o[xc], o[yc], s=26, facecolors='none', edgecolors='black', lw=0.7)
    rho = spearmanr(g[xc], g[yc])[0]          # sign as plotted: negative for false-alarm density
    a.text(0.04 if yc == 'idf1' else 0.96, 0.95, f'Spearman $\\rho$ = {rho:.2f}', transform=a.transAxes,
           ha='left' if yc == 'idf1' else 'right', va='top', fontsize=7, bbox=dict(fc='white', ec='none', alpha=0.9, pad=1.5))
    if logx: a.set_xscale('log')
    a.set_xlabel(xl); a.set_ylabel(yl); panel(a, let, x=-0.3)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', ls='', color=DET[f], ms=4, label=DET_LABEL[f]) for f in ('rfdetr', 'yolo11m', 'yolo11s')]
h.append(Line2D([], [], marker='o', ls='', mfc='none', mec='black', ms=5.5, label='F1-optimal threshold'))
fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.18), columnspacing=1.2)
save(fig, f'fig_operating_points_{DM}')
