"""Two figures from final_tables/: (1) threshold sweep (T2): tracking vs timely alerting over the confidence threshold,
mean over 19 deep detector versions, 3 seeds, verification online; (2) dark vessels found within 12 h by vessel-size
quintile (T5b, width-based mapping), deep detectors single/dual threshold and CFAR, pooled over seeds."""
import sys; sys.path.insert(0, 'paper_figs')
import numpy as np, pandas as pd
from paper_style import plt, DOUBLE, OI, DET, SCHEME, panel, save

S = pd.read_csv('final_tables/T2_threshold_sweep.csv')
fig, ax = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
for a, dm, let in zip(ax, (15, 30), 'ab'):
    g = S[(S.revisit == dm) & (S.threshold != 'F1-opt')].copy(); g['c'] = g.threshold.astype(float)
    f = S[(S.revisit == dm) & (S.threshold == 'F1-opt')].iloc[0]
    a.plot(g.c, g.IDF1, color=OI['blue'], marker='o', ms=3, label='tracking (IDF1)')
    a.plot(g.c, g.found_1h, color=OI['vermillion'], marker='s', ms=3, label='dark vessels found within 1 h')
    a.plot(g.c, g.P_d, color=OI['grey'], lw=1.0, ls='--', label='detection probability $P_d$')
    a.axvline(g.c[g.found_1h.idxmax()], color=OI['vermillion'], lw=0.7, ls=':')
    a.text(0.03, 0.04, f'{dm}-min revisits', transform=a.transAxes, fontsize=7)
    a.set_xlabel('confidence threshold'); a.set_ylim(0, 1); a.set_xlim(0.17, 0.83); panel(a, let, x=-0.12 if let == 'a' else -0.04)
ax[0].set_ylabel('share / score'); ax[1].legend(loc='upper right')
save(fig, 'fig_threshold_sweep')

B = pd.read_csv('final_tables/T5b_found_by_size.csv'); B = B[B.mapping == 'width']
fig, ax = plt.subplots(1, 2, figsize=(DOUBLE, 2.45), sharey=True, gridspec_kw=dict(wspace=0.08))
q = ['q1', 'q2', 'q3', 'q4', 'q5']; x = np.arange(5); w = 0.26
OPS = (('F1-opt', SCHEME['single'], 'deep detectors, single threshold'), ('dual', SCHEME['dual'], 'deep detectors, dual threshold'),
       ('CFAR F1-opt', DET['cfar'], 'CFAR'))
for a, dm, let in zip(ax, (15, 30), 'ab'):
    for k, (op, c, lab) in enumerate(OPS):
        r = B[(B.revisit == dm) & (B.operation == op)].iloc[0]
        a.bar(x + (k - 1) * w, [r[v] for v in q], w * 0.92, color=c, label=lab)
    a.set_xticks(x); a.set_xticklabels(['1\n(smallest)', '2', '3', '4', '5\n(largest)']); a.set_xlabel('vessel-size quintile')
    a.text(0.03, 0.93, f'{dm}-min revisits', transform=a.transAxes, fontsize=7, va='top')
    a.set_ylim(0, 1); a.grid(axis='x', visible=False); panel(a, let, x=-0.12 if let == 'a' else -0.04)
ax[0].set_ylabel('dark vessels found within 12 h')
fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.2))
save(fig, 'fig_found_by_size')
