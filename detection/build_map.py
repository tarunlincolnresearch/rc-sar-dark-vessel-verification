import re, csv, sys
import xml.etree.ElementTree as ET
from pathlib import Path

A = re.compile(r'^(?P<sid>\d+)_(?P<prod>S1[AB]_.+?)_split_b(?P<b>\d+)_in_\d+_targets__\d+__(?P<x>\d+)_+(?P<y>\d+)\.\w+$')
B = re.compile(r'^(?P<prod>S1[AB]_.+?)_split_b(?P<b>\d+)__\d+__(?P<x>\d+)_+(?P<y>\d+)\.\w+$')

def parse(fn):
    for tag, rx in (("A", A), ("B", B)):
        m = rx.match(fn)
        if m:
            d = m.groupdict()
            return dict(pattern=tag, sid=d.get("sid", ""), product=d["prod"],
                        burst=d["b"], x=int(d["x"]), y=int(d["y"]),
                        scene=f"{d['prod']}_b{d['b']}")
    return None

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
rows, bad = {}, []
for p in sorted((root/"SubAnnotations").glob("*.xml"), key=lambda q: int(q.stem)):
    fn = (ET.parse(p).getroot().findtext("filename") or "").strip()
    r = parse(fn)
    if r:
        r["tile"] = p.stem
        rows[p.stem] = r
    else:
        bad.append((p.stem, fn))

print(f"parsed {len(rows)}  unparsed {len(bad)}")
for t, f in bad[:5]:
    print("  BAD", t, f[:80])
pc = {}
for r in rows.values():
    pc[r["pattern"]] = pc.get(r["pattern"], 0) + 1
print("by pattern:", pc)
print("distinct scenes (product+burst):", len({r["scene"] for r in rows.values()}))
print("distinct products:", len({r["product"] for r in rows.values()}))

cols = ["tile", "pattern", "sid", "product", "burst", "scene", "x", "y"]
with open(root/"tile_scene_map.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols)
    w.writeheader()
    for k in sorted(rows, key=int):
        w.writerow({c: rows[k][c] for c in cols})

def load(name):
    p = root/"ImageSets"/"Main"/f"{name}.txt"
    out = []
    for ln in p.read_text(errors="replace").splitlines():
        s = ln.strip().replace("\\", "/").split("/")[-1]
        s = re.sub(r"\.(jpg|txt|xml)$", "", s).strip()
        if s:
            out.append(s)
    return out

sp = {n: load(n) for n in ("train", "val", "test")}
sc = {}
for n, v in sp.items():
    sc[n] = {rows[t]["scene"] for t in v if t in rows}
    pat = {}
    for t in v:
        k = rows[t]["pattern"] if t in rows else "?"
        pat[k] = pat.get(k, 0) + 1
    ids = [int(t) for t in v if t.isdigit()]
    print(f"{n:<6} {len(v):>6} tiles  ids {min(ids)}..{max(ids)}  "
          f"scenes {len(sc[n]):>4}  patterns {pat}")

ev = sc["val"] | sc["test"]
o1 = sc["train"] & ev
o2 = sc["val"] & sc["test"]
o3 = sc["train"] & sc["test"]
print(f"\ntrain<->eval overlap : {len(o1)}")
print(f"train<->test overlap : {len(o3)}")
print(f"val<->test   overlap : {len(o2)}")
for s in sorted(o3)[:5]:
    print("   ", s)
print("\nwrote tile_scene_map.csv")
