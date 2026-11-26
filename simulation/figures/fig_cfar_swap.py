"""CFAR counterfactual: the CFAR error model with single components replaced by those of RF-DETR.
Three outcome panels (dark-vessel AP, share found within 1 h, tracking IDF1) at 15- and 30-min revisits;
bars are means over 10 seeds with 95% intervals. Verification online. Reads final_tables/T4b_cfar_counterfactual.csv."""
import sys; sys.path.insert(0, 'paper_figs')
import numpy as np, pandas as pd
from paper_style import plt, DOUBLE, OI, panel, save

T = pd.read_csv('final_tables/T4b_cfar_counterfactual.csv')
VAR = [('cfar_own', 'CFAR as measured', OI['grey']),
       ('cfar_with_rfdetr_localisation', 'with RF-DETR localisation', OI['skyblue']),
       ('cfar_with_rfdetr_false_alarms', 'with RF-DETR false-alarm density', OI['vermillion']),
       ('cfar_with_both', 'with both', OI['blue'])]
OUT = [('AP_on', 'dark-vessel AP'), ('found1h_on', 'dark vessels found within 1 h'), ('IDF1', 'tracking IDF1')]
mv = lambda s: (float(s.split('±')[0]), float(s.split('±')[1]))
fig, ax = plt.subplots(1, 3, figsize=(DOUBLE, 2.5), gridspec_kw=dict(wspace=0.32))
w = 0.19; xs = np.arange(2)
for a, (col, lab), let in zip(ax, OUT, 'abc'):
    for k, (v, vl, c) in enumerate(VAR):
        m, h = np.array([mv(T[(T.revisit == dm) & (T.variant == v)][col].iloc[0]) for dm in (15, 30)]).T
        a.bar(xs + (k - 1.5) * w, m, w * 0.92, yerr=h, color=c, label=vl, error_kw=dict(lw=0.7, capsize=1.5, capthick=0.7))
    a.set_xticks(xs); a.set_xticklabels(['15 min', '30 min']); a.set_xlabel('revisit interval')
    a.set_ylabel(lab); a.set_ylim(0, 0.85 if col == 'IDF1' else 0.65); a.grid(axis='x', visible=False); panel(a, let, x=-0.3)
fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.17), handlelength=1.2, columnspacing=1.0)
save(fig, 'fig_cfar_swap')
