import json, sys
from pathlib import Path
from PIL import Image

src = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
MAP = {"train": "train", "val": "valid", "test": "test"}

for ysplit, csplit in MAP.items():
    idir = src/"images"/ysplit
    ldir = src/"labels"/ysplit
    if not idir.is_dir():
        print(f"skip {ysplit}: no {idir}")
        continue
    dst = out/csplit
    dst.mkdir(parents=True, exist_ok=True)

    images, anns = [], []
    aid = 0
    imgs = sorted(idir.iterdir(), key=lambda p: p.stem)
    for iid, ip in enumerate(imgs, start=1):
        if ip.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        with Image.open(ip) as im:
            W, H = im.size
        link = dst/ip.name
        if not link.exists():
            link.symlink_to(ip.resolve())
        images.append({"id": iid, "file_name": ip.name, "width": W, "height": H})

        lp = ldir/f"{ip.stem}.txt"
        if not lp.exists():
            continue
        for ln in lp.read_text().splitlines():
            p = ln.split()
            if len(p) < 5:
                continue
            cx, cy, w, h = (float(v) for v in p[1:5])
            bw, bh = w*W, h*H
            x, y = (cx*W - bw/2), (cy*H - bh/2)
            x, y = max(0.0, x), max(0.0, y)
            bw, bh = min(bw, W-x), min(bh, H-y)
            if bw <= 0 or bh <= 0:
                continue
            aid += 1
            anns.append({"id": aid, "image_id": iid, "category_id": 1,
                         "bbox": [round(x,2), round(y,2), round(bw,2), round(bh,2)],
                         "area": round(bw*bh,2), "iscrowd": 0, "segmentation": []})

    coco = {"info": {"description": "RCShip-1.0 range-compressed SAR"},
            "licenses": [{"id": 1, "name": "ODbL", "url": ""}],
            "categories": [
                {"id": 0, "name": "ships", "supercategory": "none"},
                {"id": 1, "name": "ship", "supercategory": "ships"}],
            "images": images, "annotations": anns}
    (dst/"_annotations.coco.json").write_text(json.dumps(coco))
    print(f"{csplit:<6} {len(images):>6} images  {len(anns):>6} boxes  -> {dst}")

print(f"\nwrote {out}")
