#!/usr/bin/env python3
"""Final Stage 2 analysis for the journal paper (seed = statistical unit).
Statistics: for every comparison, each seed contributes ONE value (mean over the three deep detectors, which share
the simulated world of that seed); paired Wilcoxon signed-rank test over the 10 seeds (smallest attainable p = 0.002).
Alert thresholds of the dual scheme: per detector, chosen on the tuning day (results_v5b/size_tune).
A. dual threshold under size-dependent detection (Kattegat, 1 March)
B. decomposition of the 'all combined' scenario
C. scenarios (single factors, prevalence) and long revisits
D. other sea areas (Oresund, North Sea; 1 and 12 March)
E. verification rules on the same KF-CV tracks in every scenario and area
Tables are also written as CSV files to paper_tables/.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import t as tdist, wilcoxon

AP, VA, V6, LT, ID = 'ipda_snap_AP', 'ipda_snap_VRall', 'ipda_snap_VR60', 'ipda_snap_latmed', 'idf1_IMM+AIS'
DEEP = ['rfdetr_final', 'yolo11m_final', 'yolo11s_final']
RULES = {'snapshot': 'snap', 'temporal': 'temporal_kfcv', 'EMTV': 'emtv', 'IPDA': 'ipda_full', 'selected': 'ipda_snap'}
os.makedirs('paper_tables', exist_ok=True)
pd.set_option('display.width', 240); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 40)


def load(path):
    x = pd.read_csv(f'{path}/points_all_runs.csv'); x['conf'] = x.conf.round(3)
    x['conf_hi'] = x.conf_hi.round(3) if 'conf_hi' in x else np.nan
    x['kind'] = np.where(x.conf_hi.notna(), 'dual', np.where(x.get('f1_opt', 0) == 1, 'F1-opt', 'single'))
    return x


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; n = len(v)
    if n < 2:
        return f'{np.mean(v):.3f}' if n else 'nan'
    return f'{v.mean():.3f} ±{tdist.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n):.3f}'


def test(a, b):
    """paired over seeds: a, b indexed by seed. Returns (mean diff, seeds better, n, p)."""
    x = (a - b).dropna()
    p = wilcoxon(x).pvalue if (x != 0).any() and len(x) > 1 else 1.0
    return x.mean(), int((x > 0).sum()), len(x), p


def fmt(t):
    return f'{t[0]:+.3f} ({t[1]}/{t[2]} seeds, p={t[3]:.2g})'


# per-detector thresholds chosen on the tuning day under size-dependent detection
Zt = load('results_v5b/size_tune'); CH = {}
for (m, dm), g in Zt.groupby(['model', 'delta_min']):
    s = g[(g.kind != 'dual') & (g.conf >= 0.5)].groupby('conf')[V6].mean(); d = g[g.kind == 'dual'].groupby('conf_hi')[V6].mean()
    CH[(m, dm)] = (s.idxmax() if len(s) else np.nan, d.idxmax() if len(d) else np.nan)


def pick(x, m, dm, which):
    """rows of detector m at its tuning-day threshold (nearest available); which = 'strict' or 'dual'"""
    if which == 'dual':
        g = x[(x.model == m) & (x.kind == 'dual')]; col = 'conf_hi'; c = CH.get((m, min(dm, 30)), (0, 0.5))[1]
    else:
        g = x[(x.model == m) & (x.kind != 'dual')]; col = 'conf'; c = CH.get((m, min(dm, 30)), (0.5, 0))[0]
    if not len(g):
        return g
    av = g[col].unique(); return g[g[col] == av[np.argmin(np.abs(av - c))]]


def per_seed(x, dm, which, cols):
    """per-seed means over the three deep detectors for F1-opt / strict / dual operation"""
    x = x[(x.delta_min == dm) & x.model.isin(DEEP)]
    if which == 'F1-opt':
        g = x[x.kind == 'F1-opt']
    else:
        g = pd.concat([pick(x, m, dm, which) for m in DEEP])
    return g.groupby('seed')[cols].mean()


print('tuning-day thresholds (strict single / dual alert): ' + ', '.join(f'{m} {d:.0f} min {float(v[0]):.2f}/{float(v[1]):.2f}'
                                                                     for (m, d), v in sorted(CH.items())))

# ================================================================= A
print('\n================ A. dual threshold, size-dependent detection, Kattegat 1 March (10 seeds)')
Z = load('results_v5b/size'); outA = []
for dm in (15, 30):
    f, s, d = (per_seed(Z, dm, w, [VA, V6, LT, ID]) for w in ('F1-opt', 'strict', 'dual'))
    for c, nm in ((VA, 'dark found (12 h)'), (V6, 'found within 1 h'), (LT, 'median latency (min)'), (ID, 'tracking IDF1')):
        outA.append(dict(revisit=dm, measure=nm, F1opt=ci(f[c]), strict=ci(s[c]), dual=ci(d[c])))
    outA.append(dict(revisit=dm, measure='dual vs F1-opt: found 1 h', dual=fmt(test(d[V6], f[V6]))))
    outA.append(dict(revisit=dm, measure='dual vs F1-opt: latency (lower)', dual=fmt(test(f[LT], d[LT]))))
    outA.append(dict(revisit=dm, measure='dual vs strict: IDF1', dual=fmt(test(d[ID], s[ID]))))
    outA.append(dict(revisit=dm, measure='dual vs strict: found 1 h', dual=fmt(test(d[V6], s[V6]))))
A = pd.DataFrame(outA).fillna(''); print(A.to_string(index=False)); A.to_csv('paper_tables/A_dual_threshold.csv', index=False)

# found by size quintile, pooled over seeds and detectors
fb = [f'ipda_snap_found_b{b}' for b in range(5)]; nb = [f'n_dark_b{b}' for b in range(5)]; rows = []
for dm in (15, 30):
    z = Z[Z.delta_min == dm]
    for lab, g in (('F1-opt (deep)', z[z.model.isin(DEEP) & (z.kind == 'F1-opt')]),
                   ('dual (deep)', pd.concat([pick(z, m, dm, 'dual') for m in DEEP])),
                   ('F1-opt (CFAR)', z[(z.model == 'cfar') & (z.kind == 'F1-opt')])):
        n = g[nb].fillna(0).values; fz = np.nan_to_num(g[fb].values) * n
        rows.append(dict(revisit=dm, operation=lab, **{f'q{b + 1}': fz[:, b].sum() / max(n[:, b].sum(), 1) for b in range(5)},
                         all=fz.sum() / max(n.sum(), 1), n_dark_vessel_runs=int(n.sum())))
S = pd.DataFrame(rows); print('\n-- dark vessels found by vessel-size quintile (q1 smallest), pooled\n' + S.round(3).to_string(index=False))
S.to_csv('paper_tables/A_found_by_size.csv', index=False)


def scen_table(items, title, fname, dms=(15, 30), vr=V6):
    rows = []
    for nm, path in items:
        if not os.path.exists(f'{path}/points_all_runs.csv'):
            continue
        x = load(path)
        for dm in dms:
            if dm not in set(x.delta_min):
                continue
            f, d = per_seed(x, dm, 'F1-opt', [AP, VA, V6, LT, ID]), per_seed(x, dm, 'dual', [VA, V6, LT])
            t = test(d[vr], f[vr])
            rows.append(dict(scenario=nm, revisit=dm, dark_AP=ci(f[AP]), found_F1opt=ci(f[vr]), found_dual=ci(d[vr]),
                             gain=f'{t[0]:+.3f}', seeds_better=f'{t[1]}/{t[2]}', p=f'{t[3]:.2g}',
                             latency_F1opt=ci(f[LT]), latency_dual=ci(d[LT]), IDF1=ci(f[ID]),
                             n_vessels=int(x.get('n_vessels', pd.Series([np.nan])).mean()) if 'n_vessels' in x else '',
                             dark_per_run=round(x[x.delta_min == dm].get('n_dark', pd.Series([np.nan])).mean(), 1)))
    T = pd.DataFrame(rows); print(f'\n================ {title}\n' + T.to_string(index=False)); T.to_csv(f'paper_tables/{fname}', index=False)


# ================================================================= B
scen_table([('size-dependent only', 'results_v6/d_size'), ('+ small ships 3x more often dark', 'results_v6/d_size_small'),
            ('+ AIS switched off mid-day', 'results_v6/d_size_onset'), ('+ cooperative AIS outages', 'results_v6/d_size_outage'),
            ('+ irregular revisits', 'results_v6/d_size_irreg'), ('all factors, uniform detection', 'results_v6/d_all_nosize'),
            ('all factors + size-dependent', 'results_v5b/s_realistic')],
           'B. decomposition of the "all combined" scenario (found = within 1 h)', 'B_decomposition.csv')

# ================================================================= C
scen_table([('reference (uniform detection)', 'results_v5b/s_base'), ('small ships 3x more often dark', 'results_v5b/s_darksmall'),
            ('AIS switched off mid-day', 'results_v5b/s_onset'), ('10% cooperative ships lose AIS 2 h', 'results_v5b/s_outage'),
            ('irregular revisits', 'results_v5b/s_irregular'), ('2% dark', 'results_v5b/s_prev02'), ('5% dark', 'results_v5b/s_prev05'),
            ('20% dark', 'results_v5b/s_prev20')],
           'C. scenarios, one factor at a time (found = within 1 h)', 'C_scenarios.csv')
scen_table([('long revisits, 24 h', 'results_v5b/s_long')], 'C2. long revisits (found = within the day; 30-min thresholds)',
           'C_long_revisits.csv', dms=(60, 120, 240), vr=VA)

# ================================================================= D
items = []
for a, an in (('OR', 'Oresund'), ('NS', 'North Sea')):
    for day in ('01', '12'):
        for k, kn in (('base', 'uniform'), ('size', 'size-dependent'), ('real', 'all combined')):
            items.append((f'{an} {day} Mar, {kn}', f'results_v6/a_{a}_{day}_{k}'))
scen_table([('Kattegat 01 Mar, uniform', 'results_v5b/s_base'), ('Kattegat 01 Mar, size-dependent', 'results_v6/d_size'),
            ('Kattegat 01 Mar, all combined', 'results_v5b/s_realistic')] + items,
           'D. sea areas (thresholds and tracker settings from the Kattegat tuning day; found = within 1 h)', 'D_areas.csv')

# ================================================================= E
rows = []
allsc = [('reference', 'results_v5b/s_base'), ('small ships more often dark', 'results_v5b/s_darksmall'),
         ('AIS off mid-day', 'results_v5b/s_onset'), ('cooperative outages', 'results_v5b/s_outage'),
         ('irregular revisits', 'results_v5b/s_irregular'), ('2% dark', 'results_v5b/s_prev02'), ('5% dark', 'results_v5b/s_prev05'),
         ('20% dark', 'results_v5b/s_prev20'), ('all combined', 'results_v5b/s_realistic')] + \
        [(n.replace(' Mar', ''), p) for n, p in items]
for nm, path in allsc:
    if not os.path.exists(f'{path}/points_all_runs.csv'):
        continue
    x = load(path)
    for dm in (15, 30):
        g = x[(x.delta_min == dm) & x.model.isin(DEEP) & (x.kind == 'F1-opt')].groupby('seed')[[f'{c}_AP' for c in RULES.values()]].mean()
        g.columns = list(RULES)
        bo = g.drop(columns='selected').mean().idxmax(); t = test(g['selected'], g[bo])
        rows.append(dict(scenario=nm, revisit=dm, **{r: round(g[r].mean(), 3) for r in RULES}, best_other=bo,
                         diff=f'{t[0]:+.3f}', seeds_better=f'{t[1]}/{t[2]}', p=f'{t[3]:.2g}'))
E = pd.DataFrame(rows); print('\n================ E. verification rules on the same KF-CV tracks (dark-vessel AP, F1-optimal threshold)\n'
                              + E.to_string(index=False))
E.to_csv('paper_tables/E_rules.csv', index=False)
print(f'\nselected rule best or tied in {sum((E.p.astype(float) >= 0.05) | (E["diff"].astype(float) > 0))}/{len(E)} cases; '
      f'significantly better (p<0.05) in {sum((E.p.astype(float) < 0.05) & (E["diff"].astype(float) > 0))}/{len(E)}; '
      f'significantly worse in {sum((E.p.astype(float) < 0.05) & (E["diff"].astype(float) < 0))}/{len(E)}')
print('\n-> tables written to paper_tables/')
