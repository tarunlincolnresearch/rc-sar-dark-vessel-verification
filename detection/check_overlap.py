import csv, re, sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
T = 1024

rows = {}
with open(root/"tile_scene_map.csv") as f:
    for r in csv.DictReader(f):
        rows[r["tile"]] = r

def load(name):
    out = []
    for ln in (root/"ImageSets"/"Main"/f"{name}.txt").read_text(errors="replace").splitlines():
        s = ln.strip().replace("\\", "/").split("/")[-1]
        s = re.sub(r"\.(jpg|txt|xml)$", "", s).strip()
        if s:
            out.append(s)
    return out

sp = {n: load(n) for n in ("train", "val", "test")}

xs = defaultdict(set)
for n in sp:
    for t in sp[n]:
        if t in rows:
            xs[t] = n

by_scene = defaultdict(lambda: defaultdict(list))
for t, r in rows.items():
    s = xs.get(t)
    if s:
        by_scene[r["scene"]][s].append((int(r["x"]), int(r["y"]), t))

def iou_1d(a, b, w=T):
    lo, hi = max(a, b), min(a + w, b + w)
    inter = max(0, hi - lo)
    return inter / w

worst = []
n_pairs = n_overlap = n_severe = 0
for sc, d in by_scene.items():
    tr, te = d.get("train", []), d.get("test", [])
    for (x1, y1, t1) in tr:
        for (x2, y2, t2) in te:
            n_pairs += 1
            fx, fy = iou_1d(x1, x2), iou_1d(y1, y2)
            f = fx * fy
            if f > 0:
                n_overlap += 1
                if f >= 0.25:
                    n_severe += 1
                worst.append((f, t1, t2, sc[:34], x1, y1, x2, y2))

worst.sort(reverse=True)
print(f"scenes shared train/test : {sum(1 for d in by_scene.values() if d.get('train') and d.get('test'))}")
print(f"train x test tile pairs   : {n_pairs}")
print(f"pairs with ANY overlap    : {n_overlap}")
print(f"pairs with >=25% overlap  : {n_severe}")
print(f"\ntop spatial overlaps (fraction of a tile shared):")
for f, t1, t2, sc, x1, y1, x2, y2 in worst[:12]:
    print(f"  {f*100:5.1f}%  train#{t1:<6} test#{t2:<6} ({x1},{y1}) vs ({x2},{y2})  {sc}")
if not worst:
    print("  none - tiles from shared scenes never overlap spatially")
