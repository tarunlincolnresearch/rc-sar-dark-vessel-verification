#!/usr/bin/env python3
"""Re-score existing detections after rescaling predicted boxes about their centre."""
import argparse, contextlib, io, json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def build_gt(root: Path, split: str, size: int):
    imgs, anns = [], []
    aid = 0
    ld = root/"labels"/split
    for lp in sorted(ld.glob("*.txt"), key=lambda p: int(p.stem)):
        iid = int(lp.stem)
        imgs.append({"id": iid, "file_name": f"{lp.stem}.jpg",
                     "width": size, "height": size})
        for ln in lp.read_text().splitlines():
            f = ln.split()
            if len(f) < 5:
                continue
            cx, cy, w, h = (float(v)*size for v in f[1:5])
            aid += 1
            anns.append({"id": aid, "image_id": iid, "category_id": 1,
                         "bbox": [cx-w/2, cy-h/2, w, h],
                         "area": w*h, "iscrowd": 0})
    return {"images": imgs, "annotations": anns,
            "categories": [{"id": 1, "name": "ship"}]}


def score(gt_dict, dets):
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = gt_dict
        gt.createIndex()
        if not dets:
            return (0., 0., 0.)
        dt = gt.loadRes(dets)
        e = COCOeval(gt, dt, "bbox")
        e.params.maxDets = [1, 10, 100]
        e.evaluate(); e.accumulate(); e.summarize()
    pr = e.eval["precision"][:, :, 0, 0, 2]
    def _ap(sl):
        s = pr[sl]
        s = s[s > -1]
        return float(s.mean()) if s.size else float("nan")
    return _ap(0), _ap(5), _ap(slice(None))


def rescale(dets, fw, fh):
    out = []
    for d in dets:
        x, y, w, h = d["bbox"]
        cx, cy = x + w/2, y + h/2
        nw, nh = w*fw, h*fh
        out.append({**d, "bbox": [cx-nw/2, cy-nh/2, nw, nh], "area": nw*nh})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", type=Path)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args()

    dets = json.loads(args.preds.read_text())
    for d in dets:
        d["category_id"] = 1
    gt = build_gt(args.dataset, args.split, args.size)
    print(f"{len(gt['images'])} images, {len(gt['annotations'])} gt boxes, "
          f"{len(dets)} detections\n")

    print(f"{'f_h':>5}{'f_w':>6} | {'AP50':>7}{'AP75':>7}{'AP50-95':>9}")
    print("-"*40)
    base, rows = None, []
    for fh in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0):
        a50, a75, a = score(gt, rescale(dets, 1.0, fh))
        rows.append((fh, 1.0, a50, a75, a))
        tag = "  <- baseline" if fh == 1.0 else ""
        print(f"{fh:>5.2f}{1.0:>6.2f} | {a50:>7.3f}{a75:>7.3f}{a:>9.3f}{tag}")
        if fh == 1.0:
            base = (a50, a75, a)
    print()
    for fw in (1.2, 1.5, 1.8):
        a50, a75, a = score(gt, rescale(dets, fw, 1.0))
        rows.append((1.0, fw, a50, a75, a))
        print(f"{1.0:>5.2f}{fw:>6.2f} | {a50:>7.3f}{a75:>7.3f}{a:>9.3f}")
    print()
    for fw, fh in ((1.3, 1.4), (1.5, 1.5), (1.6, 1.6)):
        a50, a75, a = score(gt, rescale(dets, fw, fh))
        rows.append((fh, fw, a50, a75, a))
        print(f"{fh:>5.2f}{fw:>6.2f} | {a50:>7.3f}{a75:>7.3f}{a:>9.3f}")

    bh = max(rows, key=lambda r: r[3])
    print(f"\nbest AP75 = {bh[3]:.3f} at f_h={bh[0]:.2f} f_w={bh[1]:.2f}")
    print(f"baseline  AP50={base[0]:.3f} AP75={base[1]:.3f} AP50-95={base[2]:.3f}")
    if bh[3] > base[1] + 0.05:
        print("\n=> A single global scale factor recovers AP75: the gap is a box-size\n"
              "   convention mismatch between splits, not a localisation failure.")
    else:
        print("\n=> No single scale factor helps much: the disagreement is per-object,\n"
              "   not a uniform offset.")


if __name__ == "__main__":
    main()