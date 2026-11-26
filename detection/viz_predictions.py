#!/usr/bin/env python3
"""Draw model predictions on test tiles from a saved predictions.json. No GPU needed."""
import argparse, json, random
from collections import defaultdict
from pathlib import Path

import numpy as np


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax+aw, bx+bw), min(ay+ah, by+bh)
    i = max(0, x1-x0) * max(0, y1-y0)
    u = aw*ah + bw*bh - i
    return i/u if u > 0 else 0.0


def load_gt(ld, stem, size):
    out = []
    p = ld/f"{stem}.txt"
    if not p.exists():
        return out
    for ln in p.read_text().splitlines():
        f = ln.split()
        if len(f) >= 5:
            cx, cy, w, h = (float(v)*size for v in f[1:5])
            out.append([cx-w/2, cy-h/2, w, h])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", type=Path)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mode", default="random",
                    choices=["random", "best", "worst", "missed", "fp"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--no-gt", dest="gt", action="store_false", default=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from PIL import Image

    dets = defaultdict(list)
    for d in json.loads(args.preds.read_text()):
        if d["score"] >= args.conf:
            dets[str(d["image_id"])].append((d["bbox"], d["score"]))

    idir = args.dataset/"images"/args.split
    ldir = args.dataset/"labels"/args.split
    stems = sorted((p.stem for p in idir.iterdir()
                    if p.suffix.lower() in (".jpg", ".png")), key=int)

    stats = {}
    for s in stems:
        g = load_gt(ldir, s, args.size)
        p = dets.get(s, [])
        used, ious = set(), []
        for gb in g:
            best, bi = 0.0, -1
            for k, (pb, _) in enumerate(p):
                if k in used:
                    continue
                v = iou(gb, pb)
                if v > best:
                    best, bi = v, k
            if bi >= 0 and best >= 0.3:
                used.add(bi)
            ious.append(best)
        stats[s] = dict(n_gt=len(g), n_pred=len(p), ious=ious,
                        mean_iou=float(np.mean(ious)) if ious else 0.0,
                        missed=sum(1 for v in ious if v < 0.3),
                        fp=len(p)-len(used))

    cand = [s for s in stems if stats[s]["n_gt"] > 0]
    if args.mode == "random":
        random.Random(args.seed).shuffle(cand); pick = cand[:args.n]
    elif args.mode == "best":
        pick = sorted(cand, key=lambda s: -stats[s]["mean_iou"])[:args.n]
    elif args.mode == "worst":
        pick = sorted([s for s in cand if stats[s]["n_pred"] > 0],
                      key=lambda s: stats[s]["mean_iou"])[:args.n]
    elif args.mode == "missed":
        pick = sorted(cand, key=lambda s: -stats[s]["missed"])[:args.n]
    else:
        pick = sorted(cand, key=lambda s: -stats[s]["fp"])[:args.n]
    if not pick:
        raise SystemExit("nothing to show")

    rows = (len(pick)+args.cols-1)//args.cols
    fig, axes = plt.subplots(rows, args.cols,
                             figsize=(3.3*args.cols, 3.6*rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, s in zip(axes, pick):
        ip = next((idir/f"{s}{e}" for e in (".jpg", ".png")
                   if (idir/f"{s}{e}").exists()), None)
        with Image.open(ip) as im:
            a = np.asarray(im.convert("L"))
        ax.imshow(a, cmap="gray", interpolation="nearest")
        if args.gt:
            for gb in load_gt(ldir, s, args.size):
                ax.add_patch(patches.Rectangle(gb[:2], gb[2], gb[3], lw=1.6,
                                               edgecolor="#39FF14", facecolor="none"))
        for pb, sc in dets.get(s, []):
            ax.add_patch(patches.Rectangle(pb[:2], pb[2], pb[3], lw=1.6,
                                           edgecolor="#FF6A00", facecolor="none",
                                           linestyle="--"))
            ax.text(pb[0], max(pb[1]-8, 12), f"{sc:.2f}", color="#FF6A00",
                    fontsize=7, weight="bold")
        st = stats[s]
        ax.set_title(f"tile {s}   gt={st['n_gt']} det={st['n_pred']}   "
                     f"IoU={st['mean_iou']:.2f}", fontsize=8)
        ax.set_xlabel("range", fontsize=7); ax.set_ylabel("azimuth", fontsize=7)
        ax.tick_params(labelsize=5)
    for ax in axes[len(pick):]:
        ax.axis("off")

    lg = "dashed orange = model prediction" if not args.gt else \
         "solid green = ground truth      dashed orange = model prediction"
    fig.suptitle(f"RCShip test split - {args.mode} - conf>={args.conf}\n{lg}",
                 fontsize=11)
    fig.tight_layout()
    o = args.out or (args.dataset/f"pred_{args.split}_{args.mode}.png")
    fig.savefig(o, dpi=130)
    print(f"wrote {o}  ({len(pick)} tiles)")

    allg = sum(stats[s]["n_gt"] for s in stems)
    allp = sum(stats[s]["n_pred"] for s in stems)
    allm = sum(stats[s]["missed"] for s in stems)
    allf = sum(stats[s]["fp"] for s in stems)
    print(f"\nwhole {args.split} split at conf>={args.conf}:")
    print(f"  gt boxes      {allg}")
    print(f"  detections    {allp}")
    print(f"  matched       {allg-allm}  ({100*(allg-allm)/max(allg,1):.1f}% recall)")
    print(f"  missed        {allm}")
    print(f"  false pos     {allf}")


if __name__ == "__main__":
    main()