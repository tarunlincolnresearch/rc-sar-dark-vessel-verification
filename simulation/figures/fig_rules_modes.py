"""Verification rules on the same tracks over the revisit interval, offline (retrospective) and online (causal).
Top: dark-vessel AP of each rule (mean over 4 test days x 10 seeds, 95% band).
Bottom: difference RW-IPDA minus IPDA with 95% interval over the 40 day-seed pairs; filled = significant after
Holm correction. Reads final_tables/T8c_rules_4days.csv and holm_all_tests.csv."""
import sys; sys.path.insert(0, 'paper_figs')
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from paper_style import plt, DOUBLE, OI, panel, save

T = pd.read_csv('final_tables/T8c_rules_4days.csv')
H = pd.read_csv('final_tables/holm_all_tests.csv'); H = H[H.table == 'T8'].reset_index(drop=True)
sel_vs_ipda = H.iloc[0::4].reset_index(drop=True)          # per (mode, revisit): first of the four tests
RULES = [('selected', 'RW-IPDA', OI['vermillion'], 2.0, 'o'), ('IPDA', 'IPDA', OI['blue'], 1.6, 's'),
         ('EMTV', 'EMTV', OI['green'], 1.2, '^'), ('temporal', 'Temporal', OI['orange'], 1.2, 'v'),
         ('snapshot', 'Snapshot', OI['grey'], 1.2, 'D')]
mv = lambda s: (float(s.split('±')[0]), float(s.split('±')[1]))
fig, ax = plt.subplots(2, 2, figsize=(DOUBLE, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.28, wspace=0.12))
for j, md in enumerate(('offline', 'online')):
    g = T[T['mode'] == md].sort_values('revisit'); x = g.revisit.values
    for col, lab, c, lw, mk in RULES:
        m, h = np.array([mv(v) for v in g[col]]).T
        ax[0, j].fill_between(x, m - h, m + h, color=c, alpha=0.15, lw=0)
        ax[0, j].plot(x, m, color=c, lw=lw, marker=mk, ms=3.5, label=lab, zorder=3 if col == 'selected' else 2)
    ax[0, j].set_ylim(0.1, 0.65); ax[0, j].text(0.5, 1.02, f'{md} verification', transform=ax[0, j].transAxes, ha='center', va='bottom')
    d = sel_vs_ipda.iloc[j * 4:(j + 1) * 4]
    for xi, (_, r) in zip(x, d.iterrows()):
        hw = tdist.ppf(0.975, r.n - 1) * abs(r['diff']) / tdist.ppf(1 - r.p / 2, r.n - 1) if 0 < r.p < 0.999 else np.nan
        sig = r.p_holm < 0.05
        if np.isfinite(hw): ax[1, j].plot([xi, xi], [r['diff'] - hw, r['diff'] + hw], color=OI['vermillion'], lw=1.0)
        ax[1, j].plot(xi, r['diff'], 'o', ms=4.5, mec=OI['vermillion'], mfc=OI['vermillion'] if sig else 'white', mew=1.0, zorder=3)
    ax[1, j].axhline(0, color='black', lw=0.7); ax[1, j].set_ylim(-0.02, 0.065)
    ax[1, j].set_xscale('log'); ax[1, j].set_xticks([5, 15, 30, 60]); ax[1, j].set_xticklabels(['5', '15', '30', '60'])
    ax[1, j].minorticks_off(); ax[1, j].set_xlabel('revisit interval (min)')
    panel(ax[0, j], 'ab'[j], x=-0.12); panel(ax[1, j], 'cd'[j], x=-0.12)
ax[0, 0].set_ylabel('dark-vessel AP'); ax[1, 0].set_ylabel('RW-IPDA − IPDA')
ax[0, 1].tick_params(labelleft=False); ax[1, 1].tick_params(labelleft=False)
ax[0, 0].legend(loc='upper right', ncol=1, handlelength=1.8)
from matplotlib.lines import Line2D
ax[1, 1].legend(handles=[Line2D([], [], marker='o', ls='', mec=OI['vermillion'], mfc=OI['vermillion'], label='significant (Holm)'),
                         Line2D([], [], marker='o', ls='', mec=OI['vermillion'], mfc='white', label='not significant')],
                loc='upper left', handletextpad=0.3)
save(fig, 'fig_rules_modes')
