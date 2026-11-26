import csv, re
from pathlib import Path
import numpy as np

RC = Path("/work/users/tgangil/DEA_Demo/data/RCShip-1.0")
YD = Path("/work/users/tgangil/DEA_Demo/data/yolo_provided")

sw = {}
for r in csv.DictReader(open(RC/"tile_scene_map.csv")):
    m = re.match(r"^S1[AB]_(IW\d|IW|EW\d?|S\d?)_", r["product"])
    sw[r["tile"]] = m.group(1) if m else "?"

print(f"{'split':<7}{'swath':<7}{'n_box':>7}{'w p50':>8}{'h p50':>8}"
      f"{'area p50':>10}{'ar p50':>8}")
for s in ("train", "val", "test"):
    ld = YD/"labels"/s
    if not ld.is_dir():
        continue
    g = {}
    for lp in ld.glob("*.txt"):
        k = sw.get(lp.stem, "?")
        for ln in lp.read_text().splitlines():
            p = ln.split()
            if len(p) >= 5:
                g.setdefault(k, []).append((float(p[3])*1024, float(p[4])*1024))
    for k in sorted(g, key=lambda x: -len(g[x])):
        a = np.array(g[k])
        if len(a) < 30:
            continue
        w, h = a[:, 0], a[:, 1]
        print(f"{s:<7}{k:<7}{len(a):>7}{np.median(w):>8.1f}{np.median(h):>8.1f}"
              f"{np.median(w*h):>10.0f}{np.median(h/w):>8.2f}")
    print()
