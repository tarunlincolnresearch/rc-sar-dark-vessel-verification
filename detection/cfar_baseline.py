#!/usr/bin/env python3
"""Classical CFAR baseline for ship detection in range-compressed SAR tiles (journal extension).

Range-compressed targets are long, faint streaks along azimuth (image rows = azimuth, columns = range): in a
single row a ship is only ~10% brighter than its surroundings, but averaged over its azimuth extent it stands
out clearly. The detector therefore integrates over windows as tall as real ships:
  1. optional log domain;
  2. windows of height h (10th/50th/90th percentile of the TRAINING box heights, or the median only) slide
     along azimuth (stride h/8); each window is averaged along azimuth into one range profile;
  3. extended-target cell-averaging CFAR along range on each profile (ships are wider than one range cell,
     so the cell under test is a block of w cells, w = 10th/50th/90th percentile of the TRAINING box widths,
     or the median only): t = (mean of the block - mean of 2w reference cells each side) / sd of the
     reference cells; every local maximum of t with t >= Z0 = 1 (a low candidate floor; the operating
     point is set later by the score threshold) is one detection: box = w cells x window, score = t;
  4. overlapping detections of the same ship are removed by greedy suppression (IoU > 0.3 or > 70% of the
     smaller box inside a stronger one);
  5. optional box refinement in azimuth (selected on validation): each box's azimuth extent is fitted to the
     ship as the contiguous run of rows that maximises the summed contrast of its range band against
     flanking columns (minus half the mean contrast); its range position and width are kept;
  6. score = 1 - exp(-(t - Z0) / s), with s set on the validation split so that the validation
     F1-optimal operating point falls at score 0.5 (a monotonic rescaling: it does not change AP or any
     operating point, it only places them on the same 0-1 scale as the learned detectors).
Protocol: the configuration (domain, window heights, block widths, refinement) is selected on a random subset of the
VALIDATION split by AP50; the selected detector is then run once on the test split and written as COCO-style
predictions (image_id = tile number, bbox = [x, y, w, h], score), so that errmodel_v2.py scores it exactly
like the learned detectors. Runtime per tile (one CPU core) is reported.
Usage: python code/cfar_baseline.py --out runs/cfar [--n-val 600] [--workers 16]
"""
import argparse, itertools, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from errmodel_v2 import coco_ap, greedy, iou_matrix  # noqa: E402

D = Path('data/yolo_provided')
Z0, MAX_DET = 1.0, 300                     # Z0 = candidate floor; the operating point is set by the score threshold


def read_labels(split, imgs, W, H):
    gt = {}
    for ip in imgs:
        lp = D / 'labels' / split / (ip.stem + '.txt'); rows = []
        if lp.exists():
            rows = [l.split() for l in lp.read_text().splitlines() if l.strip()]
        b = [[float(r[1]) * W, float(r[2]) * H, float(r[3]) * W, float(r[4]) * H] for r in rows if len(r) >= 5]
        gt[ip.stem] = np.array(b, float).reshape(-1, 4)
    return gt


def split_images(split):
    return sorted((D / 'images' / split).glob('*.jpg'))


def range_cfar(p, G, N):
    """1-D CA-CFAR along range: reference = N cells each side outside G guard cells each side."""
    k_out, k_in = 2 * (G + N) + 1, 2 * G + 1
    s_out = ndi.uniform_filter1d(p, k_out, mode='reflect') * k_out
    s_in = ndi.uniform_filter1d(p, k_in, mode='reflect') * k_in
    q_out = ndi.uniform_filter1d(p * p, k_out, mode='reflect') * k_out
    q_in = ndi.uniform_filter1d(p * p, k_in, mode='reflect') * k_in
    n = k_out - k_in
    mu = (s_out - s_in) / n; var = (q_out - q_in) / n - mu * mu
    return (p - mu) / np.sqrt(np.maximum(var, 1e-9))


def nms(D, iou_thr=0.3, cont_thr=0.7):
    """Greedy suppression by score: drop a box if IoU > iou_thr or if it lies mostly inside a kept box."""
    if len(D) == 0:
        return D
    D = D[np.argsort(-D[:, 4], kind='stable')]
    x0, x1 = D[:, 0] - D[:, 2] / 2, D[:, 0] + D[:, 2] / 2; y0, y1 = D[:, 1] - D[:, 3] / 2, D[:, 1] + D[:, 3] / 2
    ar = D[:, 2] * D[:, 3]; keep = np.ones(len(D), bool)
    for i in range(len(D)):
        if not keep[i]:
            continue
        j = np.arange(i + 1, len(D)); j = j[keep[j]]
        if len(j) == 0:
            break
        iw = np.clip(np.minimum(x1[i], x1[j]) - np.maximum(x0[i], x0[j]), 0, None)
        ih = np.clip(np.minimum(y1[i], y1[j]) - np.maximum(y0[i], y0[j]), 0, None)
        inter = iw * ih
        bad = (inter / (ar[i] + ar[j] - inter + 1e-9) > iou_thr) | (inter / np.minimum(ar[i], ar[j]) > cont_thr)
        keep[j[bad]] = False
    return D[keep]


def extended_cfar(p, w):
    """Extended-target CA-CFAR along range: cell under test = mean over w cells; reference = 2w cells each
    side (immediately adjacent). Returns t = (mean_in - mean_ref) / sd_ref for every centre cell."""
    k_in, k_out = int(w), int(5 * w)
    s_in = ndi.uniform_filter1d(p, k_in, mode='reflect') * k_in
    s_out = ndi.uniform_filter1d(p, k_out, mode='reflect') * k_out
    q_in = ndi.uniform_filter1d(p * p, k_in, mode='reflect') * k_in
    q_out = ndi.uniform_filter1d(p * p, k_out, mode='reflect') * k_out
    n = k_out - k_in
    mu = (s_out - s_in) / n; var = (q_out - q_in) / n - mu * mu
    return (s_in / k_in - mu) / np.sqrt(np.maximum(var, 1e-9))


def detect(img, cfg):
    """Sliding azimuth windows as tall as real ships -> range profile -> extended-target CFAR at ship widths
    -> one ship-sized box per local maximum of t (t >= Z0); overlapping boxes removed by suppression.
    Returns detections (cx, cy, w, h, t), sorted by t."""
    x = img.astype(np.float64)
    if cfg['domain'] == 'log':
        x = np.log1p(x)
    H = x.shape[0]; cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
    out = []
    for h in cfg['heights']:
        h = int(min(h, H)); st = max(h // 8, 8)
        starts = list(range(0, H - h + 1, st))
        if starts[-1] + h < H:
            starts.append(H - h)
        for y0 in starts:
            prof = (cs[y0 + h] - cs[y0]) / h
            for w in cfg['widths']:
                t = extended_cfar(prof, w)
                pk = np.where((t >= Z0) & (t == ndi.maximum_filter1d(t, int(w) | 1, mode='nearest')))[0]
                for c in pk:
                    out.append((c + 0.5, y0 + h / 2, float(w), h, float(t[c])))
    out = nms(np.array(out, float).reshape(-1, 5))
    if cfg.get('refine'):
        out = nms(np.array([refine(x, d) for d in out], float).reshape(-1, 5))
    return out[:MAX_DET]


def max_segment(v):
    """Contiguous segment with the largest sum (Kadane); returns (start, stop)."""
    best, cur, s0, bs, be = -np.inf, 0.0, 0, 0, 1
    for i, x in enumerate(v):
        if cur <= 0:
            cur, s0 = x, i
        else:
            cur += x
        if cur > best:
            best, bs, be = cur, s0, i + 1
    return bs, be


def refine(x, d):
    """Fit a detected box to the ship in azimuth: per-row contrast r(y) of the box's range band against
    flanking columns (2w each side), over the detection window extended by half its height each way; the
    box spans the contiguous rows maximising sum(r(y) - tau), tau = half the mean contrast inside the
    detection window (a matched-segment estimate, robust to per-row speckle). The range position and width
    from the CFAR block are kept (refining them snaps onto narrow bright range lines). Score unchanged."""
    H, W = x.shape; cx, cy, w, h, sc = d; w = max(w, 4.0)
    a, b = int(max(cx - w / 2, 0)), int(min(cx + w / 2, W))
    fl = np.r_[np.arange(max(a - 2 * int(w), 0), a), np.arange(b, min(b + 2 * int(w), W))]
    if b - a < 2 or len(fl) < 4:
        return d
    s0, s1 = int(max(cy - h, 0)), int(min(cy + h, H))
    r = x[s0:s1, a:b].mean(1) - x[s0:s1][:, fl].mean(1)
    y0w, y1w = int(max(cy - h / 2, 0)) - s0, int(min(cy + h / 2, H)) - s0
    tau = 0.5 * r[y0w:y1w].mean()
    if tau <= 0:
        return d
    i0, i1 = max_segment(r - tau); y0, y1 = s0 + i0, s0 + i1
    if y1 - y0 < 16:
        return d
    return (cx, (y0 + y1) / 2, w, float(y1 - y0), sc)


_CFG = None
def _init(cfg):
    global _CFG; _CFG = cfg
def _work(path):
    img = np.asarray(Image.open(path).convert('L'))
    t = time.perf_counter(); dets = detect(img, _CFG)
    return Path(path).stem, dets, time.perf_counter() - t


def run(cfg, imgs, workers):
    with Pool(workers, initializer=_init, initargs=(cfg,)) as p:
        res = p.map(_work, [str(i) for i in imgs], chunksize=8)
    return {s: d for s, d, _ in res}, float(np.mean([t for _, _, t in res]))


def best_f1(preds, gt, thr=0.5):
    sc, tp, n = [], [], sum(len(v) for v in gt.values())
    for k, G in gt.items():
        P = preds.get(k, np.zeros((0, 5)))
        if len(P):
            sc.append(P[:, 4]); tp.append(greedy(iou_matrix(P[:, :4], G), thr) >= 0)
    if not sc:
        return 0.0, float('nan')
    s = np.concatenate(sc); o = np.argsort(-s, kind='stable'); t = np.concatenate(tp)[o]
    f1 = 2 * np.cumsum(t) / (np.arange(1, len(t) + 1) + n); i = int(np.argmax(f1))
    return float(f1[i]), float(s[o][i])


def rescale(P, s):
    return {k: np.column_stack([v[:, :4], 1.0 - np.exp(-np.maximum(v[:, 4] - Z0, 0) / s)]) for k, v in P.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/cfar'); ap.add_argument('--n-val', type=int, default=600)
    ap.add_argument('--workers', type=int, default=16); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    tr = split_images('train'); W, H = Image.open(tr[0]).size
    gtr = np.concatenate([v for v in read_labels('train', tr, W, H).values() if len(v)])
    p90w = np.percentile(gtr[:, 2], 90)
    print(f'tile {W}x{H} px | training boxes {len(gtr)}: median w {np.median(gtr[:, 2]):.1f} h {np.median(gtr[:, 3]):.1f} | '
          f'p90 w {p90w:.1f} h {np.percentile(gtr[:, 3], 90):.1f} (w = range, h = azimuth)', flush=True)

    va = split_images('val'); rng = np.random.default_rng(a.seed)
    if a.n_val and a.n_val < len(va):
        va = sorted(rng.choice(va, a.n_val, replace=False))
    gva = read_labels('val', va, W, H)
    hq = [int(round(v)) for v in np.percentile(gtr[:, 3], [10, 50, 90])]
    wq = [int(round(v)) for v in np.percentile(gtr[:, 2], [10, 50, 90])]
    grid = []
    for dom, hs, ws, rf in itertools.product(('lin', 'log'), ('median', 'q10/q50/q90'), ('median', 'q10/q50/q90'), (False, True)):
        grid.append(dict(domain=dom, hs=hs, heights=[hq[1]] if hs == 'median' else hq,
                         ws=ws, widths=[wq[1]] if ws == 'median' else wq, refine=rf))
    print(f'\nselection on {len(va)} validation tiles ({sum(len(v) for v in gva.values())} boxes), {len(grid)} configurations')
    print('domain  heights          widths         refine  AP50   F1max  cover@0.1 cover@0.5  det/tile  ms/tile', flush=True)
    rows, cache = [], {}
    for i, cfg in enumerate(grid):
        P, ms = run(cfg, va, a.workers); cache[i] = P
        ap50 = coco_ap(P, gva, list(gva), 0.5); f1, zopt = best_f1(P, gva)
        nd = sum(len(v) for v in P.values()) / len(va)
        cov = np.concatenate([iou_matrix(P[k][:, :4], G).max(0) if len(P.get(k, [])) else np.zeros(len(G))
                              for k, G in gva.items() if len(G)])
        rows.append(dict(**cfg, AP50=ap50, F1=f1, z_opt=zopt, cover01=float(np.mean(cov >= 0.1)),
                         cover05=float(np.mean(cov >= 0.5)), det_per_tile=nd, ms_per_tile=1000 * ms))
        print(f'{cfg["domain"]:5s}  {str(cfg["heights"]):16s} {str(cfg["widths"]):13s}  {str(cfg["refine"]):6s}  {ap50:.3f}  {f1:.3f}  '
              f'{np.mean(cov >= 0.1):8.2f}  {np.mean(cov >= 0.5):8.2f}  {nd:7.1f}  {1000 * ms:7.1f}', flush=True)
    bi = max(range(len(rows)), key=lambda i: rows[i]['AP50']); best = rows[bi]
    cfg = {k: best[k] for k in ('domain', 'hs', 'heights', 'ws', 'widths', 'refine')}
    s = max((best['z_opt'] - Z0) / np.log(2), 1e-3)          # validation F1-optimum -> score 0.5
    print(f'\nselected on validation: {cfg}  (AP50 {best["AP50"]:.3f}, F1 {best["F1"]:.3f} at t {best["z_opt"]:.2f}; '
          f'score scale s = {s:.2f})', flush=True)

    te = split_images('test'); gte = read_labels('test', te, W, H)
    P, ms = run(cfg, te, a.workers); P = rescale(P, s)
    coco = [dict(image_id=int(k), category_id=0, score=round(float(d[4]), 5),
                 bbox=[round(float(d[0] - d[2] / 2), 2), round(float(d[1] - d[3] / 2), 2), float(d[2]), float(d[3])])
            for k, v in P.items() for d in v]
    json.dump(coco, open(out / 'cfar_test.json', 'w'))
    ap50 = coco_ap(P, gte, list(gte), 0.5); f1, conf = best_f1(P, gte)
    print(f'test: {len(te)} tiles, {len(coco)} detections ({len(coco) / len(te):.1f}/tile) | AP50 {ap50:.3f}  '
          f'F1max {f1:.3f} at score {conf:.3f} | {1000 * ms:.1f} ms/tile (one core)')
    json.dump(dict(train_p90_w=p90w, train_width_q=wq, train_height_q=hq, n_val=len(va), selection=rows, selected=cfg,
                   score_scale=s, test=dict(AP50=ap50, F1=f1, conf=conf, ms_per_tile=1000 * ms, n_det=len(coco))),
              open(out / 'cfar_summary.json', 'w'), indent=1)
    print(f'-> {out}/cfar_test.json, {out}/cfar_summary.json')


if __name__ == '__main__':
    main()
