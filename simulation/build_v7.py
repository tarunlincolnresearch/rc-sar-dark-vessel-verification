import json, numpy as np, pandas as pd
# (1) clean error models in the presets format used by --mode main, and duplicate rates
C = json.load(open('errmodels_clean.json')); em, sc = C['error_models'], C['scores']
pre, dup = {}, {}
for d in ('rfdetr', 'yolo11m', 'yolo11s'):
    pre[f'{d}_final'] = em[f'{d}_final_loose']
    o = sc[f'{d}_final']['f1_opt']; pl = o['loose']['pd']
    dup[d] = round(min(o['loose']['dup_per_tile'] / max(pl * 3051 / 2788, 1e-6), 1.0), 4)
json.dump({'error_models': pre}, open('errmodels_clean_loose.json', 'w'), indent=1)
open('dup_clean.sh', 'w').write(''.join(f'DUP_{d}={v}\n' for d, v in dup.items()))
for d in pre: print(f'  {d:14s} {pre[d]}  dup_rate {dup[d.split("_")[0]]}')
# (2) size-dependent points with CONTRAST quintiles instead of width quintiles (robustness of the size mapping)
T = pd.read_csv('gt_hits.csv')
q = np.nanpercentile(T.contrast, [20, 40, 60, 80]); T['bin'] = np.searchsorted(q, T.contrast.values, side='right')
def spd(m, c):
    s = T[m].fillna(-1).values; ok = T.contrast.notna().values
    return [float((s[(T.bin.values == b) & ok] >= c - 1e-9).mean()) for b in range(5)]
KEY = ['rfdetr_final', 'yolo11m_final', 'yolo11s_final', 'cfar']
out = []
for p in json.load(open('points_clean.json')):
    if p['model'] in KEY and (p['f1_opt'] or round(p['conf'], 2) in (0.5, 0.7)):
        out.append(dict(p, size_pd=spd(p['model'], p['conf'])))
for p in json.load(open('points_dual_clean.json')):
    if p['model'] in KEY and round(p['conf_hi'], 2) in (0.5, 0.7, 0.8):
        lo, hi = spd(p['model'], p['conf']), spd(p['model'], p['conf_hi'])
        out.append(dict(p, size_pd=lo, size_hi=[min(h / max(l, 1e-9), 1.0) for h, l in zip(hi, lo)]))
json.dump(out, open('points_size_contrast.json', 'w'), indent=1)
print('contrast quintile edges:', q.round(3), '|', len(out), 'contrast-size points')
for p in out:
    if p.get('f1_opt') == 1:
        print(f"  {p['model']:14s} P_d by contrast quintile {np.round(p['size_pd'], 3)} (mean {np.mean(p['size_pd']):.3f}, overall {p['pd']:.3f})")
