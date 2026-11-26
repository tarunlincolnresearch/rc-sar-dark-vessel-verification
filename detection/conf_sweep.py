import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

P, D = Path(sys.argv[1]), Path(sys.argv[2])
split = sys.argv[3] if len(sys.argv) > 3 else "test"
SIZE, MIN_IOU = 1024, 0.5

def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax+aw, bx+bw), min(ay+ah, by+bh)
    i = max(0, x1-x0)*max(0, y1-y0)
    u = aw*ah + bw*bh - i
    return i/u if u > 0 else 0.0

gt = defaultdict(list)
for lp in (D/"labels"/split).glob("*.txt"):
    for ln in lp.read_text().splitlines():
        f = ln.split()
        if len(f) >= 5:
            cx, cy, w, h = (float(v)*SIZE for v in f[1:5])
            gt[lp.stem].append([cx-w/2, cy-h/2, w, h])
ngt = sum(len(v) for v in gt.values())

alld = defaultdict(list)
for d in json.loads(P.read_text()):
    alld[str(d["image_id"])].append((d["bbox"], d["score"]))

print(f"{ngt} gt boxes, matching at IoU>={MIN_IOU}\n")
print(f"{'conf':>6}{'det':>7}{'TP':>7}{'FP':>7}{'FN':>7}"
      f"{'prec':>8}{'recall':>8}{'F1':>8}")
print("-"*60)
rows = []
for c in (0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.60,0.70):
    tp = fp = 0
    for k in set(list(gt)+list(alld)):
        g = list(gt.get(k, []))
        p = sorted([x for x in alld.get(k, []) if x[1] >= c],
                   key=lambda x: -x[1])
        used = set()
        for pb, _ in p:
            best, bi = 0.0, -1
            for j, gb in enumerate(g):
                if j in used: continue
                v = iou(gb, pb)
                if v > best: best, bi = v, j
            if bi >= 0 and best >= MIN_IOU:
                used.add(bi); tp += 1
            else:
                fp += 1
    fn = ngt - tp
    pr = tp/max(tp+fp, 1); rc = tp/max(ngt, 1)
    f1 = 2*pr*rc/max(pr+rc, 1e-9)
    rows.append((c, pr, rc, f1))
    print(f"{c:>6.2f}{tp+fp:>7}{tp:>7}{fp:>7}{fn:>7}"
          f"{pr:>8.3f}{rc:>8.3f}{f1:>8.3f}")

b = max(rows, key=lambda r: r[3])
print(f"\nbest F1 = {b[3]:.3f} at conf={b[0]:.2f}  (P={b[1]:.3f} R={b[2]:.3f})")
r90 = [r for r in rows if r[1] >= 0.90]
if r90:
    h = max(r90, key=lambda r: r[2])
    print(f"highest recall at precision>=0.90: R={h[2]:.3f} at conf={h[0]:.2f}")
