"""Forest plot: gain of dual- over single (F1-optimal) threshold operation in the share of dark vessels
found within 1 h (online), with 95% confidence intervals over 10 seeds, for every scenario and sea area.
Filled markers: significant after Holm-Bonferroni correction within the block (as in the paper's tables).
Reads only final_tables/ (T6a, T6b, T6d and holm_all_tests.csv)."""
import sys; sys.path.insert(0, 'paper_figs')
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from paper_style import plt, DOUBLE, OI, SCHEME, panel, save

H = pd.read_csv('final_tables/holm_all_tests.csv')
def block(tab, fname, rename=None, drop=()):
    s = pd.read_csv(f'final_tables/{fname}'); h = H[H.table == tab].reset_index(drop=True).iloc[0::2].reset_index(drop=True)  # online tests
    s['diff'], s['n'], s['p'], s['p_holm'] = h['diff'].values, h['n'].values, h['p'].values, h['p_holm'].values
    if rename: s['scenario'] = s.scenario.map(lambda v: rename.get(v, v))
    return s[~s.scenario.isin(drop)]
A = block('T6a', 'T6a_scenarios.csv', {'reference': 'Reference', 'small ships 3x more often dark': 'Small ships 3× more often dark',
          'AIS switched off mid-day': 'AIS switched off mid-day', '10% cooperative ships lose AIS 2 h': 'Cooperative AIS outages',
          'irregular revisits': 'Irregular revisits', '2% dark': '2% of vessels dark', '5% dark': '5% of vessels dark', '20% dark': '20% of vessels dark'})
B = block('T6b', 'T6b_decomposition.csv', {'size-dependent only': 'Size-dependent detection', '+ small ships more often dark': '  + small ships more often dark',
          '+ AIS off mid-day': '  + AIS off mid-day', '+ cooperative outages': '  + cooperative outages', '+ irregular revisits': '  + irregular revisits',
          'all factors, uniform detection': 'All factors, uniform detection', 'all factors + size-dependent': 'All factors, size-dependent'})
C = block('T6d', 'T6d_areas.csv', drop=('Kattegat 01, uniform', 'Kattegat 01, size-dependent', 'Kattegat 01, all combined'))
C['scenario'] = C.scenario.str.replace('Oresund', 'Øresund').str.replace(' 01,', ', 1 Mar:').str.replace(' 12,', ', 12 Mar:')
blocks = [('Single factors (Kattegat)', A), ('Combined factors (Kattegat)', B), ('Other sea areas', C)]

def ci(d, p, n):
    if p >= 0.999 or d == 0: return np.nan
    se = abs(d) / tdist.ppf(1 - p / 2, n - 1); return tdist.ppf(0.975, n - 1) * se

labels = []; rows = []
for title, df in blocks:
    labels.append(('title', title))
    for sc in df.scenario.unique():
        labels.append(('row', sc)); rows.append(sc)
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.155 * len(labels) + 0.6), sharey=True)
ypos = {}; y = 0; tpos = []
for kind, lab in labels:
    if kind == 'title': tpos.append((y, lab)); y += 1
    else: ypos[lab] = y; y += 1
for ax, dm, let in zip(axes, (15, 30), 'ab'):
    for _, df in blocks:
        for _, r in df[df.revisit == dm].iterrows():
            yy = ypos[r.scenario]; h = ci(r['diff'], r.p, r.n); sig = r.p_holm < 0.05
            col = SCHEME['dual'] if r['diff'] > 0 else OI['blue']
            if np.isfinite(h): ax.plot([r['diff'] - h, r['diff'] + h], [yy, yy], color=col, lw=1.0, alpha=0.9)
            ax.plot(r['diff'], yy, 'o', ms=4.2, mec=col, mfc=col if sig else 'white', mew=1.0, zorder=3)
    ax.axvline(0, color='black', lw=0.7)
    for yt, _ in tpos: ax.axhline(yt - 0.5, color='#BBBBBB', lw=0.5)
    ax.set_xlim(-0.30, 0.36); ax.set_xlabel('gain in dark vessels found within 1 h\n(dual minus single threshold)')
    ax.text(0.5, 1.01, f'{dm}-min revisits', transform=ax.transAxes, ha='center', va='bottom', fontsize=8)
    ax.grid(axis='y', visible=False); panel(ax, let, x=-0.04)
axes[0].set_yticks([ypos[s] for s in rows]); axes[0].set_yticklabels(rows)
for yt, lab in tpos:
    axes[0].annotate(lab, xy=(0, yt), xycoords=('axes fraction', 'data'), xytext=(-4, 0), textcoords='offset points',
                     ha='right', va='center', fontweight='bold')
axes[0].set_ylim(y - 0.5, -0.7); axes[0].tick_params(axis='y', length=0)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker='o', ls='', mec=OI['grey'], mfc=OI['grey'], label='significant after Holm correction'),
                    Line2D([], [], marker='o', ls='', mec=OI['grey'], mfc='white', label='not significant'),
                    Line2D([], [], color=SCHEME['dual'], label='dual threshold better'), Line2D([], [], color=OI['blue'], label='single threshold better')],
           loc='lower center', ncol=4, bbox_to_anchor=(0.55, -0.045), handletextpad=0.4, columnspacing=1.2)
fig.subplots_adjust(wspace=0.08)
save(fig, 'fig_dual_forest')
