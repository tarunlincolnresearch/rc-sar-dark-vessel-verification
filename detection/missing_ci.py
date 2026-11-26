import json, re, sys, glob
from pathlib import Path
import numpy as np
sys.path.insert(0, 'code')
from errmodel_v2 import load_gt, load_preds, iou_matrix, greedy, coco_ap, TILE_KM2
gt = load_gt(); keep = {Path(l.strip()).stem for l in open('data/clean_test_strict.txt') if l.strip()}
tiles = [t for t in sorted(gt) if t in keep]; nT = len(tiles); print('clean tiles', nT, '| ships', sum(len(gt[t]) for t in tiles))
items = {k: v.replace('$O', 'runs/final_ckpt') for k, v in re.findall(r'(\w+)=(\S+\.json)', open('code/calib.sbatch').read())}
print('prediction files from calib.sbatch:', items)
CONF = {'yolo11s': 0.325, 'yolo11m': 0.35, 'rfdetr': 0.475, 'cfar': 0.475}
rng = np.random.default_rng(0)
for name, path in items.items():
    c = next((v for k, v in CONF.items() if k in name.lower()), None)
    if c is None or not Path(path).exists():
        print(name, 'skipped', path); continue
    P = load_preds(path); hit = np.zeros(nT); fa = np.zeros(nT); ng = np.zeros(nT)
    for i, k in enumerate(tiles):
        Pk = P.get(k, np.zeros((0, 5))); Pk = Pk[Pk[:, 4] >= 0.05]; G = gt[k]; ng[i] = len(G)
        M = iou_matrix(Pk[:, :4], G); gl = greedy(M, 0.1)
        ov = (M >= 0.1).any(1) if len(G) else np.zeros(len(Pk), bool); s = Pk[:, 4] >= c
        hit[i] = ((gl >= 0) & s).sum(); fa[i] = ((gl < 0) & ~ov & s).sum()
    B = rng.integers(0, nT, (2000, nT))
    pd_b = hit[B].sum(1) / ng[B].sum(1); la_b = fa[B].sum(1) / nT / TILE_KM2
    print(f'{name:16s} conf {c}: P_d {hit.sum()/ng.sum():.3f} [{np.percentile(pd_b,2.5):.3f}, {np.percentile(pd_b,97.5):.3f}]'
          f' | lambda {fa.sum()/nT/TILE_KM2*1e4:.2f} [{np.percentile(la_b,2.5)*1e4:.2f}, {np.percentile(la_b,97.5)*1e4:.2f}] e-4 /km2')
    if 'cfar' in name.lower():
        aps = [coco_ap(P, gt, tiles, t) for t in np.arange(0.5, 0.951, 0.05)]
        print(f'   CFAR clean: AP50 {aps[0]:.4f} AP75 {aps[5]:.5f} AP50:95 {np.mean(aps):.5f}')
print('\n== F1-optimal thresholds of all detector versions (>= 0.5 cannot use alert 0.5)')
for f in ('runs/errmodel_v2/errmodels_clean.json', 'runs/ckpt_series/errmodels_series_clean.json'):
    if Path(f).exists():
        for m, v in json.load(open(f))['scores'].items():
            print(f'   {m:28s} {v["f1_opt"]["conf"]:.3f}' + ('   <-- >= 0.5' if v['f1_opt']['conf'] >= 0.5 else ''))
print('\n== CFAR timing lines in logs')
for f in glob.glob('runs/**/*cfar*.log', recursive=True) + glob.glob('logs/*cfar*') + glob.glob('*cfar*.out'):
    for l in open(f, errors='ignore'):
        if re.search(r'ms|sec|s/tile|tiles/s|time', l, re.I): print('  ', f, '|', l.strip()[:160])
