import collections, re, sys
from pathlib import Path

src = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()

def load(n):
    p = src/"ImageSets"/"Main"/f"{n}.txt"
    seen, o = set(), []
    for ln in p.read_text(errors="replace").splitlines():
        s = ln.strip().replace("\\", "/").split("/")[-1]
        s = re.sub(r"\.\w+$", "", s).strip()
        if s and s not in seen:
            seen.add(s)
            o.append(s)
    return o

sp = {n: load(n) for n in ("train", "val", "test")}

h = collections.defaultdict(list)
hf = src/"tile_hashes.txt"
if hf.exists():
    for ln in hf.read_text().splitlines():
        a, b = ln.split()
        h[a].append(Path(b).stem)

evalset = set(sp["val"]) | set(sp["test"])
drop = set()
for v in h.values():
    if len(v) > 1 and any(t in evalset for t in v):
        for t in v:
            if t in set(sp["train"]):
                drop.add(t)
sp["train"] = [t for t in sp["train"] if t not in drop]
print(f"dropped {len(drop)} train tiles duplicating a val/test tile: {sorted(drop)}")

IM, LB = src/"JPEGSubImages", src/"SubYOLOtxt"
tot = collections.Counter()
box = collections.Counter()
ars = []
for n, tiles in sp.items():
    di, dl = out/"images"/n, out/"labels"/n
    di.mkdir(parents=True, exist_ok=True)
    dl.mkdir(parents=True, exist_ok=True)
    miss = 0
    for t in tiles:
        si, sl = IM/f"{t}.jpg", LB/f"{t}.txt"
        if not si.exists() or not sl.exists():
            miss += 1
            continue
        for s, d in ((si, di/f"{t}.jpg"), (sl, dl/f"{t}.txt")):
            if not d.exists():
                d.symlink_to(s)
        lines = [l for l in sl.read_text().splitlines() if l.strip()]
        tot[n] += 1
        box[n] += len(lines)
        if len(lines) == 0:
            box[n+"_empty"] += 1
        for l in lines:
            p = l.split()
            if len(p) >= 5:
                w, hh = float(p[3]), float(p[4])
                if w > 0:
                    ars.append(hh/w)
    if miss:
        print(f"  WARNING {n}: {miss} tiles missing image or label")

(out/"data.yaml").write_text(
    f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
    "nc: 1\nnames:\n  0: ship\n")

print()
for n in ("train", "val", "test"):
    print(f"  {n:<6} {tot[n]:>6} imgs  {box[n]:>7} boxes  {box[n+'_empty']:>5} empty")
if ars:
    ars.sort()
    q = lambda p: round(ars[int(p*(len(ars)-1))], 2)
    print(f"\n  aspect ratio h/w  p5={q(.05)}  p50={q(.5)}  p95={q(.95)}  n={len(ars)}")
print(f"\n  wrote {out/'data.yaml'}")
