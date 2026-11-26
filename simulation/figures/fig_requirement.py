"""Requirement chart: share of dark vessels found within 1 h (RW-IPDA online, single threshold) against the false-alarm
density, for P_d in {0.60, 0.75, 0.90} (colours), sigma_az in {150, 400, 1300} m (columns) and revisit intervals of
15, 30 and 60 min (rows). Bands: 95% t-intervals over 10 seeds. Markers: the measured detectors (clean error models),
placed in the column closest to their azimuth error and interpolated in log(lambda) and P_d. Dashed line: 50%.
Reads results_v9/grid_*/points_all_runs.csv."""
import sys, glob; sys.path.insert(0, 'paper_figs')
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from paper_style import plt, DOUBLE, DET, DET_LABEL, OI, panel, save

V = 'ipda_snap_c_VR60'
G = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('results_v9/grid_*/points_all_runs.csv'))])
PD_COL = {0.6: '#BCBDDC', 0.75: '#807DBA', 0.9: '#3F007D'}   # sequential purples (distinct from detector colours)
MEAS = [('rfdetr', 6.9e-4, 0.882, 366, 'o'), ('yolo11m', 7.8e-4, 0.870, 444, 's'),
        ('yolo11s', 7.3e-4, 0.864, 450, '^'), ('cfar', 4.49e-3, 0.830, 1338, 'D')]
sig = sorted(G.sigma_az_m.unique()); dms = (15, 30, 60)
fig, ax = plt.subplots(3, 3, figsize=(DOUBLE, 5.9), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08, hspace=0.22))
for i, dm in enumerate(dms):
    for j, sz in enumerate(sig):
        a = ax[i, j]; a.axhline(0.5, color=OI['grey'], lw=0.7, ls='--', zorder=1)
        for p in sorted(G.pd.unique()):
            h = G[(G.delta_min == dm) & (G.sigma_az_m == sz) & (G.pd == p)].groupby('fa_per_km2')[V]
            m, s, n = h.mean(), h.std(ddof=1), h.count(); hw = tdist.ppf(0.975, n - 1) * s / np.sqrt(n)
            c = PD_COL[round(p, 2)]
            a.fill_between(m.index, (m - hw).clip(0, 1), (m + hw).clip(0, 1), color=c, alpha=0.18, lw=0)
            a.plot(m.index, m.values, color=c, lw=1.5, marker='o', ms=2.5, label=f'$P_d$ = {p:.2f}', zorder=3)
        gg = G[(G.delta_min == dm) & (G.sigma_az_m == sz)].groupby(['pd', 'fa_per_km2'])[V].mean().reset_index()
        for k, lam, p, s_, mk in MEAS:
            if sig[int(np.argmin([abs(np.log(s_ / x)) for x in sig]))] != sz: continue
            vals = [np.interp(np.log10(lam), np.log10(q.fa_per_km2), q[V]) for _, q in gg.groupby('pd')]
            yv = np.interp(p, sorted(gg.pd.unique()), vals)
            a.plot(lam, yv, marker=mk, ms=5.5, mfc=DET[k], mec='black', mew=0.7, ls='none', zorder=5, label=DET_LABEL[k])
        a.set_xscale('log'); a.set_ylim(0, 0.85); a.minorticks_off()
        if i == 0: a.set_title(f'$\\sigma_{{az}}$ = {sz:.0f} m', fontsize=8)
        if j == 0: a.set_ylabel(f'{dm}-min revisits\nfound within 1 h')
        if i == len(dms) - 1: a.set_xlabel('false-alarm density $\\lambda$ (km$^{-2}$)')
        panel(a, 'abcdefghi'[3 * i + j], x=-0.04 if j else -0.3, y=1.02)
hl = {}
for a in ax.flat:
    for h, l in zip(*a.get_legend_handles_labels()): hl.setdefault(l, h)
order = ['$P_d$ = 0.60', '$P_d$ = 0.75', '$P_d$ = 0.90', 'RF-DETR', 'YOLO11m', 'YOLO11s', 'CFAR']
fig.legend([hl[l] for l in order if l in hl], [l for l in order if l in hl], loc='lower center', ncol=7,
           bbox_to_anchor=(0.5, -0.045), columnspacing=1.0, handletextpad=0.3)
save(fig, 'fig_requirement_chart')
