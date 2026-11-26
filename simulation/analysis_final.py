#!/usr/bin/env python3
"""FINAL Stage 2 analysis for the journal paper: every number from results_v9 (sar_ais_tracking_v7.py), with the
selected verification rule reported in two modes:
  offline (retrospective) : evidence from all detections of a track (columns ipda_snap_*)  - daily review
  online  (causal)        : evidence only up to the current pass (columns ipda_snap_c_*)    - real-time alerting
Timeliness (found within 1 h, latency) is meaningful only online; AP is reported in both modes.
Statistics: the seed is the unit (each seed = mean over the three deep detectors, which share its simulated world);
for the 19-model operating-point runs (3 seeds) the detector is the unit. Paired t-tests (Wilcoxon signed-rank p kept
as a robustness check); Holm-Bonferroni correction within each table (final_tables/holm_all_tests.csv).
Thresholds of the strict single / dual schemes are chosen per detector on the tuning day (2 March), per mode.
Writes tables to final_tables/ and the requirement chart to final_figures/.
"""
import glob, json, os, re, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as tdist, ttest_1samp, wilcoxon

R = 'results_v9'
os.makedirs('final_tables', exist_ok=True); os.makedirs('final_figures', exist_ok=True)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 34)
DEEP = ['rfdetr_final', 'yolo11m_final', 'yolo11s_final']
ID = 'idf1_IMM+AIS'
MODES = {'offline': 'ipda_snap', 'online': 'ipda_snap_c'}
col = lambda mode, m: f'{MODES[mode]}_{m}'


def ci(v, d=3):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; n = len(v)
    if n < 2:
        return f'{np.mean(v):.{d}f}' if n else 'nan'
    return f'{v.mean():.{d}f} ±{tdist.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n):.{d}f}'


CUR, TESTS = '?', []                         # every test is registered under its table for Holm-Bonferroni correction


def test(a, b):
    """Paired test over the units (seeds, day x seed pairs or detector versions). Primary: paired t-test (two-sided);
    the Wilcoxon signed-rank p is kept as a robustness check (its smallest attainable value with 10 units is 0.002)."""
    x = (pd.Series(a) - pd.Series(b)).dropna()
    if len(x) < 2 or not (x != 0).any():
        p_t = p_w = 1.0
    else:
        p_w = wilcoxon(x).pvalue
        p_t = ttest_1samp(x, 0.0).pvalue if x.std(ddof=1) > 0 else 0.0
    TESTS.append(dict(table=CUR, diff=x.mean(), n=len(x), better=int((x > 0).sum()), p=p_t, p_wilcoxon=p_w))
    return x.mean(), int((x > 0).sum()), len(x), p_t


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


fmt = lambda t: f'{t[0]:+.3f} ({t[1]}/{t[2]}, p={t[3]:.2g})'


def show(T, title, fname):
    print(f'\n================ {title}\n' + T.to_string(index=False)); T.to_csv(f'final_tables/{fname}', index=False)


def load(tag):
    x = pd.read_csv(f'{R}/{tag}/points_all_runs.csv'); x['conf'] = x.conf.round(3)
    x['conf_hi'] = x.conf_hi.round(3) if 'conf_hi' in x else np.nan
    x['kind'] = np.where(x.conf_hi.notna(), 'dual', np.where(x.get('f1_opt', 0) == 1, 'F1-opt', 'single'))
    return x


ex = lambda tag: os.path.exists(f'{R}/{tag}/points_all_runs.csv')

# F1-optimal thresholds (clean error models) for the 19-model runs
f1c = {}
for f in ('errmodels_clean.json', 'errmodels_series_clean.json'):
    for k, v in json.load(open(f))['scores'].items():
        f1c[k] = round(min(v['sweep'], key=lambda q: abs(q['conf'] - v['f1_opt']['conf']))['conf'], 3)

# ===================================================================== 1. operating-point study (19 models x 7-8 thresholds)
CUR = 'T1'
S, St = load('clean_test'), load('clean_tune'); D, Dt = load('dual_clean_test'), load('dual_clean_tune')
for x in (S, St, D, Dt):
    x['is_f1'] = [abs(c - f1c.get(m, -9)) < 1e-6 for m, c in zip(x.model, x.conf)]
deep19 = lambda x: x[x.model != 'cfar']
rows = []
for dm in (15, 30):
    g = deep19(S[S.delta_min == dm]).groupby('name').agg(
        {**{col(md, 'AP'): 'mean' for md in MODES}, col('online', 'VR60'): 'mean', ID: 'mean',
         'AP50': 'first', 'fa_per_km2': 'first', 'P': 'first', 'pd': 'first', 'F1': 'first'})
    for y, yn in ((col('offline', 'AP'), 'dark AP offline'), (col('online', 'AP'), 'dark AP online'),
                  (col('online', 'VR60'), 'found 1 h online'), (ID, 'tracking IDF1')):
        rows.append(dict(revisit=dm, outcome=yn, n_points=len(g), **{
            xn: round(spearmanr(g[x] if x != 'fa_per_km2' else -np.log(g[x]), g[y])[0], 2)
            for x, xn in (('AP50', 'AP50'), ('fa_per_km2', '-log lambda'), ('P', 'precision'), ('pd', 'P_d'), ('F1', 'F1'))}))
show(pd.DataFrame(rows), '1. operating-point study: Spearman rho over all deep operating points', 'T1_operating_points.csv')

# ===================================================================== 2. threshold sweep: tracking vs online verification
CUR = 'T2'
ROUND = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]; rows = []
for dm in (15, 30):
    g = deep19(S[S.delta_min == dm])
    for c in ROUND + ['F1-opt']:
        h = g[g.is_f1] if c == 'F1-opt' else g[g.conf == c]
        rows.append(dict(revisit=dm, threshold=c, P_d=round(h.pd.mean(), 3), lam=f'{h.fa_per_km2.mean():.1e}',
                         found_12h=round(h[col('online', 'VRall')].mean(), 3), found_1h=round(h[col('online', 'VR60')].mean(), 3),
                         latency=round(h[col('online', 'latmed')].mean(), 1), IDF1=round(h[ID].mean(), 3)))
show(pd.DataFrame(rows), '2. threshold sweep (mean over 19 deep detector versions; verification ONLINE)', 'T2_threshold_sweep.csv')


# ===================================================================== 3. dual threshold, 19 detector versions (detector = unit)
CUR = 'T3'
def dual19(mode):
    V6, VA, LT = col(mode, 'VR60'), col(mode, 'VRall'), col(mode, 'latmed'); out = []
    for dm in (15, 30):
        c_s = deep19(St[(St.delta_min == dm) & St.conf.isin(ROUND)]).groupby('conf')[V6].mean().idxmax()
        c_d = deep19(Dt[Dt.delta_min == dm]).groupby('conf_hi')[V6].mean().idxmax()
        one = deep19(S[(S.delta_min == dm) & S.is_f1]).groupby('model')[[VA, V6, LT, ID]].mean()
        st = deep19(S[(S.delta_min == dm) & (S.conf == c_s)]).groupby('model')[[VA, V6, LT, ID]].mean()
        du = deep19(D[(D.delta_min == dm) & (D.conf_hi == c_d)]).groupby('model')[[VA, V6, LT, ID]].mean()
        M = one.join(st, rsuffix='_st', how='inner').join(du, rsuffix='_du', how='inner')
        out.append(dict(mode=mode, revisit=dm, thresholds=f'strict {c_s} / alert {c_d}', n_detectors=len(M),
                        found1h=f'{M[V6].mean():.3f} / {M[V6 + "_st"].mean():.3f} / {M[V6 + "_du"].mean():.3f}',
                        latency=f'{M[LT].mean():.0f} / {M[LT + "_st"].mean():.0f} / {M[LT + "_du"].mean():.0f}',
                        IDF1=f'{M[ID].mean():.3f} / {M[ID + "_st"].mean():.3f} / {M[ID + "_du"].mean():.3f}',
                        dual_vs_F1=fmt(test(M[V6 + '_du'], M[V6])), dual_vs_strict_IDF1=fmt(test(M[ID + '_du'], M[ID + '_st'])),
                        dual_vs_strict_found=fmt(test(M[V6 + '_du'], M[V6 + '_st']))))
    return out


show(pd.DataFrame(dual19('online') + dual19('offline')),
     '3. dual threshold over 19 detector versions (values: F1-opt / strict / dual; detector = unit)', 'T3_dual_19models.csv')

# ===================================================================== 4. CFAR
CUR = 'T4'
rows = []
for dm in (15, 30):
    x = S[S.delta_min == dm]
    for m in DEEP + ['cfar']:
        h = x[(x.model == m) & x.is_f1] if m != 'cfar' else x[x.model == 'cfar']
        for c, hh in ([('F1-opt', h)] if m != 'cfar' else [(f'{c:.3f}', h[h.conf == c]) for c in sorted(h.conf.unique())]):
            rows.append(dict(revisit=dm, detector=m, threshold=c, P_d=round(hh.pd.mean(), 3), lam=f'{hh.fa_per_km2.mean():.1e}',
                             sig_az=round(hh.sigma_az_m.mean()), AP_off=round(hh[col('offline', 'AP')].mean(), 3),
                             AP_on=round(hh[col('online', 'AP')].mean(), 3), found1h_on=round(hh[col('online', 'VR60')].mean(), 3),
                             latency_on=round(hh[col('online', 'latmed')].mean()), IDF1=round(hh[ID].mean(), 3)))
show(pd.DataFrame(rows), '4a. CFAR vs deep detectors (3 seeds)', 'T4a_cfar.csv')
if ex('cfar_attr'):
    x = load('cfar_attr'); rows = []
    for dm in (15, 30):
        for nm in ('cfar_own', 'cfar_with_rfdetr_localisation', 'cfar_with_rfdetr_false_alarms', 'cfar_with_both'):
            h = x[(x.delta_min == dm) & (x.model == nm)]
            rows.append(dict(revisit=dm, variant=nm, AP_off=ci(h[col('offline', 'AP')]), AP_on=ci(h[col('online', 'AP')]),
                             found1h_on=ci(h[col('online', 'VR60')]), IDF1=ci(h[ID])))
    show(pd.DataFrame(rows), '4b. CFAR counterfactual: which weakness matters (10 seeds)', 'T4b_cfar_counterfactual.csv')

# ===================================================================== helpers for the 3-detector, 10-seed runs
Zt = load('size_tune')
CH = {md: {} for md in MODES}
for md in MODES:
    for (m, dm), g in Zt.groupby(['model', 'delta_min']):
        s = g[(g.kind != 'dual') & (g.conf >= 0.5)].groupby('conf')[col(md, 'VR60')].mean()
        d = g[g.kind == 'dual'].groupby('conf_hi')[col(md, 'VR60')].mean()
        CH[md][(m, dm)] = (s.idxmax() if len(s) else np.nan, d.idxmax() if len(d) else np.nan)
print('\nper-detector thresholds chosen on 2 March (strict single / dual alert):')
for md in MODES:
    print(f'  {md:8s}', ', '.join(f'{m[:7]} {d:.0f}min {v[0]}/{v[1]}' for (m, d), v in sorted(CH[md].items())))


def pick(x, m, dm, which, md):
    j = 1 if which == 'dual' else 0
    g = x[(x.model == m) & ((x.kind == 'dual') if which == 'dual' else (x.kind != 'dual'))]
    c = CH[md].get((m, min(dm, 30)), (0.5, 0.5))[j]; k = 'conf_hi' if which == 'dual' else 'conf'
    if not len(g):
        return g
    av = g[k].unique(); return g[g[k] == av[np.argmin(np.abs(av - c))]]


def per_seed(x, dm, which, cols, md='online'):
    x = x[(x.delta_min == dm) & x.model.isin(DEEP)]
    g = x[x.kind == 'F1-opt'] if which == 'F1-opt' else pd.concat([pick(x, m, dm, which, md) for m in DEEP])
    return g.groupby('seed')[cols].mean()


# ===================================================================== 5. dual threshold, size-dependent detection (10 seeds)
CUR = 'T5'
Z = load('size'); rows = []
for md in MODES:
    V6, VA, LT = col(md, 'VR60'), col(md, 'VRall'), col(md, 'latmed'); cc = [VA, V6, LT, ID]
    for dm in (15, 30):
        f, s, d = (per_seed(Z, dm, w, cc, md) for w in ('F1-opt', 'strict', 'dual'))
        rows.append(dict(mode=md, revisit=dm, found12h=f'{f[VA].mean():.3f} / {s[VA].mean():.3f} / {d[VA].mean():.3f}',
                         found1h=f'{ci(f[V6])} / {ci(s[V6])} / {ci(d[V6])}', latency=f'{f[LT].mean():.0f} / {s[LT].mean():.0f} / {d[LT].mean():.0f}',
                         IDF1=f'{f[ID].mean():.3f} / {s[ID].mean():.3f} / {d[ID].mean():.3f}',
                         dual_vs_F1_found1h=fmt(test(d[V6], f[V6])), dual_vs_F1_latency=fmt(test(f[LT], d[LT])),
                         dual_vs_strict_IDF1=fmt(test(d[ID], s[ID])), dual_vs_strict_found1h=fmt(test(d[V6], s[V6]))))
show(pd.DataFrame(rows), '5. dual threshold, size-dependent detection, 10 seeds (values: F1-opt / strict / dual)', 'T5_dual_size.csv')
rows = []
for lab, tag in (('width', 'size'), ('contrast', 'size_contrast')):
    if not ex(tag):
        continue
    Zx = load(tag)
    for dm in (15, 30):
        for op in ('F1-opt', 'dual'):
            g = Zx[(Zx.delta_min == dm) & Zx.model.isin(DEEP) & (Zx.kind == 'F1-opt')] if op == 'F1-opt' else \
                pd.concat([pick(Zx[Zx.delta_min == dm], m, dm, 'dual', 'online') for m in DEEP])
            fb = [f'ipda_snap_c_found_b{b}' for b in range(5)]; nb = [f'n_dark_b{b}' for b in range(5)]
            n = g[nb].fillna(0).values; fz = np.nan_to_num(g[fb].values) * n
            rows.append(dict(mapping=lab, revisit=dm, operation=op, **{f'q{b + 1}': round(fz[:, b].sum() / max(n[:, b].sum(), 1), 3) for b in range(5)},
                             all=round(fz.sum() / max(n.sum(), 1), 3), dark_vessel_runs=int(n.sum())))
    g = Zx[Zx.model == 'cfar']
    for dm in (15, 30):
        h = g[(g.delta_min == dm) & (g.kind == 'F1-opt')]; n = h[nb].fillna(0).values; fz = np.nan_to_num(h[fb].values) * n
        rows.append(dict(mapping=lab, revisit=dm, operation='CFAR F1-opt', **{f'q{b + 1}': round(fz[:, b].sum() / max(n[:, b].sum(), 1), 3) for b in range(5)},
                         all=round(fz.sum() / max(n.sum(), 1), 3), dark_vessel_runs=int(n.sum())))
show(pd.DataFrame(rows), '5b. dark vessels found within 12 h (online) by vessel-size quintile (q1 smallest), pooled', 'T5b_found_by_size.csv')


# ===================================================================== 6. scenarios, decomposition, long revisits, sea areas
CUR = 'T6'
def scen(items, title, fname, dms=(15, 30), meas='VR60'):
    global CUR
    CUR = fname.split('_')[0]; rows = []
    for nm, tag in items:
        if not ex(tag):
            continue
        x = load(tag)
        for dm in dms:
            if dm not in set(x.delta_min):
                continue
            r = dict(scenario=nm, revisit=dm)
            for md in ('online', 'offline'):
                V, LT, AP = col(md, meas), col(md, 'latmed'), col(md, 'AP')
                f, d = per_seed(x, dm, 'F1-opt', [V, LT, AP, ID], md), per_seed(x, dm, 'dual', [V, LT], md)
                t = test(d[V], f[V])
                if md == 'online':
                    r.update(dark_AP_on=ci(f[AP]), found_F1=ci(f[V]), found_dual=ci(d[V]), gain=f'{t[0]:+.3f}', seeds=f'{t[1]}/{t[2]}',
                             p=f'{t[3]:.2g}', latency_F1_dual=f'{f[LT].mean():.0f} / {d[LT].mean():.0f}', IDF1=ci(f[ID]))
                else:
                    r.update(dark_AP_off=ci(f[AP]), gain_offline=f'{t[0]:+.3f} (p={t[3]:.2g})')
            r['dark_per_run'] = round(x[x.delta_min == dm].n_dark.mean(), 1) if 'n_dark' in x else ''
            rows.append(r)
    show(pd.DataFrame(rows), title, fname)


scen([('reference', 's_base'), ('small ships 3x more often dark', 's_darksmall'), ('AIS switched off mid-day', 's_onset'),
      ('10% cooperative ships lose AIS 2 h', 's_outage'), ('irregular revisits', 's_irregular'), ('2% dark', 's_prev02'),
      ('5% dark', 's_prev05'), ('20% dark', 's_prev20')], '6a. scenarios, one factor at a time (found = within 1 h)', 'T6a_scenarios.csv')
scen([('size-dependent only', 'd_size'), ('+ small ships more often dark', 'd_size_small'), ('+ AIS off mid-day', 'd_size_onset'),
      ('+ cooperative outages', 'd_size_outage'), ('+ irregular revisits', 'd_size_irreg'), ('all factors, uniform detection', 'd_all_nosize'),
      ('all factors + size-dependent', 's_realistic')], '6b. decomposition of the all-combined scenario', 'T6b_decomposition.csv')
scen([('long revisits, 24 h', 's_long')], '6c. long revisits (found = within the day)', 'T6c_long.csv', dms=(60, 120, 240), meas='VRall')
items = [('Kattegat 01, uniform', 's_base'), ('Kattegat 01, size-dependent', 'd_size'), ('Kattegat 01, all combined', 's_realistic')] + \
        [(f'{an} {day}, {kn}', f'a_{a}_{day}_{k}') for a, an in (('OR', 'Oresund'), ('NS', 'North Sea')) for day in ('01', '12')
         for k, kn in (('base', 'uniform'), ('size', 'size-dependent'), ('real', 'all combined'))]
scen(items, '6d. sea areas (Kattegat tuning transferred)', 'T6d_areas.csv')

# ===================================================================== 7. verification rules on the same KF-CV tracks
CUR = 'T7'
RUL = {'offline': {'snapshot': 'snap', 'temporal': 'temporal_kfcv', 'EMTV': 'emtv', 'IPDA': 'ipda_full', 'selected': 'ipda_snap'},
       'online': {'snapshot': 'snap', 'temporal': 'temporal_kfcv_c', 'EMTV': 'emtv_c', 'IPDA': 'ipda_full', 'selected': 'ipda_snap_c'}}
all_sc = [('reference', 's_base'), ('small ships more often dark', 's_darksmall'), ('AIS off mid-day', 's_onset'),
          ('cooperative outages', 's_outage'), ('irregular revisits', 's_irregular'), ('2% dark', 's_prev02'), ('5% dark', 's_prev05'),
          ('20% dark', 's_prev20'), ('all combined', 's_realistic')] + [(n, t) for n, t in items[3:]]
rows = []
for nm, tag in all_sc:
    if not ex(tag):
        continue
    x = load(tag)
    for dm in (15, 30):
        for md, rr in RUL.items():
            g = x[(x.delta_min == dm) & x.model.isin(DEEP) & (x.kind == 'F1-opt')].groupby('seed')[[f'{c}_AP' for c in rr.values()]].mean()
            g.columns = list(rr); bo = g.drop(columns='selected').mean().idxmax(); t = test(g['selected'], g[bo])
            rows.append(dict(scenario=nm, revisit=dm, mode=md, **{r: round(g[r].mean(), 3) for r in rr}, best_other=bo,
                             diff=round(t[0], 3), seeds_better=f'{t[1]}/{t[2]}', p=t[3]))
E = pd.DataFrame(rows); show(E.assign(p=E.p.map(lambda v: f'{v:.2g}')), '7. verification rules, all scenarios and areas (dark-vessel AP)', 'T7_rules.csv')
for md in MODES:
    e = E[E['mode'] == md]
    print(f'   {md}: selected best or tied {((e.p >= 0.05) | (e["diff"] > 0)).sum()}/{len(e)}, significantly better '
          f'{((e.p < 0.05) & (e["diff"] > 0)).sum()}/{len(e)}, significantly worse {((e.p < 0.05) & (e["diff"] < 0)).sum()}/{len(e)}')

# ===================================================================== 8. consistency runs (main mode)
CUR = 'T8'
dark = lambda tag: pd.read_csv(f'{R}/{tag}/dark_all_runs.csv'); mot = lambda tag: pd.read_csv(f'{R}/{tag}/mot_all_runs.csv')
M = mot('main_rfdetr'); rows = []
for (dm, tr), g in M.groupby(['delta_min', 'tracker']):
    rows.append(dict(revisit=dm, tracker=tr, IDF1=ci(g.idf1), MOTA=ci(g.mota), IDR_dark=ci(g.dark_idr), IDR_AIS=ci(g.ais_idr), switches=ci(g.num_switches, 1)))
show(pd.DataFrame(rows), '8a. tracking on real trajectories (RF-DETR, 10 seeds)', 'T8a_tracking.csv')
rows = []
for d in ('rfdetr', 'yolo11m', 'yolo11s'):
    X, Mo = dark(f'main_{d}'), mot(f'main_{d}')
    for dm, g in X.groupby('delta_min'):
        rows.append(dict(detector=d, revisit=dm, AP_off=ci(g[col('offline', 'AP')]), AP_on=ci(g[col('online', 'AP')]),
                         found_at_1_alert_on=ci(g[col('online', 'VR1')]), found1h_on=ci(g[col('online', 'VR60')]),
                         latency_on=ci(g[col('online', 'latmed')], 1), IDF1=ci(Mo[(Mo.delta_min == dm) & (Mo.tracker == 'IMM+AIS')].idf1)))
show(pd.DataFrame(rows), '8b. effect of the detector', 'T8b_detectors.csv')
D4 = pd.concat([dark('main_rfdetr').assign(day='01')] + [dark(f'day_{d}').assign(day=d) for d in ('05', '12', '19')])
D4 = D4[D4.delta_min.isin([5, 15, 30, 60])]; rows = []
for md, rr in (('offline', {**RUL['offline'], 'EMTV no reliability': 'emtv_noRel', 'EMTV no identity': 'emtv_noId'}), ('online', RUL['online'])):
    for dm, g in D4.groupby('delta_min'):
        r = dict(mode=md, revisit=dm, **{n: ci(g[f'{c}_AP']) for n, c in rr.items()})
        for n in ('IPDA', 'temporal', 'EMTV'):
            r[f'sel vs {n}'] = fmt(test(g[f'{rr["selected"]}_AP'].values, g[f'{rr[n]}_AP'].values))
        r['sel vs IPDA, found@1'] = fmt(test(g[f'{rr["selected"]}_VR1'].values, g['ipda_full_VR1'].values))
        rows.append(r)
show(pd.DataFrame(rows), '8c. rules on the same tracks, 4 test days x 10 seeds (day x seed = unit)', 'T8c_rules_4days.csv')
X = dark('variant_select'); X = X[X.delta_min.isin([5, 15, 30, 60])]
v = {k: round(X[f'{c}_AP'].mean(), 3) for k, c in (('EMTV', 'emtv'), ('EMTV no reliability', 'emtv_noRel'), ('EMTV no identity', 'emtv_noId'), ('selected', 'ipda_snap'))}
print('\n================ 8d. variant selection on 2 March (offline AP, mean 5-60 min):', v, '-> chosen:', max(v, key=v.get),
      '| online: selected', round(X['ipda_snap_c_AP'].mean(), 3), 'EMTV', round(X['emtv_c_AP'].mean(), 3))


def cover(tag):
    f = f'v9_{tag}.log'
    if not os.path.exists(f):
        return ''
    c = re.findall(r'(\d+) entries, covering (\S+)%', open(f).read())
    return f'{np.mean([int(a) for a, _ in c]):.0f} entries, {np.nanmean([float(b) for _, b in c if b != "nan"] or [np.nan]):.0f}%' if c else ''


cl = [('none (reference)', 'main_rfdetr')] + [(f'{n} sites, no map', f'persist_{n}') for n in (10, 25, 50, 100)] + \
     [(f'{n} sites, oracle map {int(m * 100)}%', f'persist_{n}_mask_{m}') for n in (25, 100) for m in (0.5, 0.8, 0.95, 1.0)] + \
     [(f'{n} sites, learned map', f'learned_{n}') for n in (0, 25, 100)] + \
     [('25 sites seen 50%, learned (q 0.3)', 'intermittent_pd0.5'), ('25 sites seen 30%, learned (q 0.2)', 'intermittent_pd0.3')]
rows = []
for nm, tag in cl:
    X = dark(tag); r = dict(clutter=nm, map=cover(tag))
    for dm in (15, 30):
        g = X[X.delta_min == dm]; r[f'AP off {dm}'] = ci(g[col('offline', 'AP')]); r[f'AP on {dm}'] = ci(g[col('online', 'AP')])
        r[f'found@1 on {dm}'] = ci(g[col('online', 'VR1')])
    rows.append(r)
show(pd.DataFrame(rows), '8e. persistent clutter and clutter maps', 'T8e_clutter.csv')

# ===================================================================== 9. requirement chart (online, found within 1 h)
CUR = 'T9'
G = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/grid_*/points_all_runs.csv'))])
V6 = col('online', 'VR60')
g = G.groupby(['delta_min', 'sigma_az_m', 'pd', 'fa_per_km2'])[[V6, col('online', 'AP'), col('offline', 'AP'), ID]].mean().reset_index()
g.to_csv('final_tables/T9_requirement_grid.csv', index=False); rows = []
for (dm, sz, p), h in g.groupby(['delta_min', 'sigma_az_m', 'pd']):
    h = h.sort_values('fa_per_km2'); lx = np.log10(h.fa_per_km2.values); y = h[V6].values; r = dict(revisit=dm, sigma_az=sz, P_d=p)
    for tgt in (0.3, 0.5):
        ok = np.where(y >= tgt)[0]
        if not len(ok):
            r[f'lambda_max(found1h>={tgt})'] = 'never'
        elif ok[-1] == len(y) - 1:
            r[f'lambda_max(found1h>={tgt})'] = f'>={h.fa_per_km2.values[-1]:g}'
        else:
            i = ok[-1]; fr = (y[i] - tgt) / max(y[i] - y[i + 1], 1e-9); r[f'lambda_max(found1h>={tgt})'] = f'{10 ** (lx[i] + fr * (lx[i + 1] - lx[i])):.1e}'
    rows.append(r)
show(pd.DataFrame(rows), '9. requirement chart (ONLINE): largest false-alarm rate per km^2 for a target share found within 1 h', 'T9_requirements.csv')
# ===================================================================== 10. training-seed variance (YOLO11s retrained twice)
CUR = 'T10'
if ex('train_seeds'):
    x = load('train_seeds'); rows = []
    for dm in (15, 30):
        for m, g in x[x.delta_min == dm].groupby('model'):
            f, d = g[g.kind == 'F1-opt'], g[g.kind == 'dual']
            rows.append(dict(revisit=dm, training=m, AP50=round(f.AP50.mean(), 3), P_d=round(f.pd.mean(), 3), lam=f'{f.fa_per_km2.mean():.1e}',
                             AP_off=ci(f[col('offline', 'AP')]), AP_on=ci(f[col('online', 'AP')]), found1h_F1=ci(f[col('online', 'VR60')]),
                             found1h_dual=ci(d[col('online', 'VR60')]), IDF1=ci(f[ID])))
    T = pd.DataFrame(rows); show(T, '10. training-seed variance: YOLO11s trained three times (online verification)', 'T10_training_seeds.csv')
    for dm in (15, 30):
        g = x[(x.delta_min == dm) & (x.kind == 'F1-opt')].groupby('model')[[col('online', 'AP'), ID]].mean()
        print(f'   {dm} min: spread across trainings: AP online {g.iloc[:, 0].max() - g.iloc[:, 0].min():.3f}, IDF1 {g[ID].max() - g[ID].min():.3f}')

H = pd.DataFrame(TESTS)
if len(H):
    H['p_holm'] = H.groupby('table').p.transform(lambda v: holm(v.values))
    H.to_csv('final_tables/holm_all_tests.csv', index=False)
    S_ = H.groupby('table').agg(tests=('p', 'size'), sig_raw=('p', lambda v: int((v < 0.05).sum())),
                                sig_holm=('p_holm', lambda v: int((v < 0.05).sum())),
                                sig_wilcoxon_raw=('p_wilcoxon', lambda v: int((v < 0.05).sum())))
    print('\n================ Holm-Bonferroni correction within each table (paired t-tests, alpha 0.05)\n' + S_.to_string())
print('\n-> final_tables/ written')
