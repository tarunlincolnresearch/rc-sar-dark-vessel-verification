#!/usr/bin/env python3
"""
03_contact_sheet.py -- draw ground-truth boxes on sampled tiles and save a grid PNG.

Run this after 02_to_yolo.py and LOOK AT THE OUTPUT WITH YOUR OWN EYES before
launching a single training job. Silently-wrong coordinate conventions
(xy swapped, off-by-one, unnormalised) are the single most common cause of
"my detector gets 0 AP" and they are invisible in the metrics.

Usage:
    python 03_contact_sheet.py /scratch/you/rcship_yolo_scene --split train --n 16
    python 03_contact_sheet.py ... --prefer-nonempty --sar-stretch
"""

import argparse
import random
from pathlib import Path

import numpy as np

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def load_gray(p: Path, sar_stretch: bool):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(p) as im:
        a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    a = a.astype(np.float32)
    if sar_stretch or a.dtype != np.uint8:
        a = np.log1p(np.maximum(a, 0))
        lo, hi = np.percentile(a, (1, 99))
        a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255.0
    elif a.max() > 255:
        a = a / a.max() * 255.0
    return a.astype(np.uint8)


def read_yolo(p: Path, W, H):
    out = []
    if not p.exists():
        return out
    for ln in p.read_text().splitlines():
        parts = ln.split()
        if len(parts) < 5:
            continue
        _c, cx, cy, w, h = parts[0], *(float(x) for x in parts[1:5])
        out.append(((cx - w / 2) * W, (cy - h / 2) * H,
                    (cx + w / 2) * W, (cy + h / 2) * H))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="YOLO dataset root (has images/ labels/)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefer-nonempty", action="store_true",
                    help="only sample tiles that actually contain ships")
    ap.add_argument("--sar-stretch", action="store_true",
                    help="log-magnitude + 1/99 percentile stretch (use for 16-bit/float)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")  # headless compute node
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    idir = args.dataset / "images" / args.split
    ldir = args.dataset / "labels" / args.split
    if not idir.is_dir():
        raise SystemExit(f"missing {idir}")

    imgs = sorted(p for p in idir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.prefer_nonempty:
        keep = [p for p in imgs if (ldir / f"{p.stem}.txt").exists()
                and (ldir / f"{p.stem}.txt").stat().st_size > 0]
        if keep:
            imgs = keep
    random.Random(args.seed).shuffle(imgs)
    imgs = imgs[: args.n]
    if not imgs:
        raise SystemExit("nothing to plot")

    cols = args.cols
    rows = (len(imgs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    total = 0

    for ax, p in zip(axes, imgs):
        a = load_gray(p, args.sar_stretch)
        H, W = a.shape[:2]
        ax.imshow(a, cmap="gray", interpolation="nearest")
        boxes = read_yolo(ldir / f"{p.stem}.txt", W, H)
        total += len(boxes)
        for x0, y0, x1, y1 in boxes:
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                           lw=1.2, edgecolor="lime",
                                           facecolor="none"))
        ax.set_title(f"{p.stem[:26]}  n={len(boxes)}", fontsize=7)
        ax.set_xlabel("range (x)", fontsize=6)
        ax.set_ylabel("azimuth (y)", fontsize=6)
        ax.tick_params(labelsize=5)
    for ax in axes[len(imgs):]:
        ax.axis("off")

    fig.suptitle(f"{args.dataset.name} / {args.split} -- {total} GT boxes shown. "
                 "Boxes must sit ON the streaks.", fontsize=11)
    fig.tight_layout()
    outp = args.out or (args.dataset / f"contact_sheet_{args.split}.png")
    fig.savefig(outp, dpi=130)
    print(f"wrote {outp}  ({len(imgs)} tiles, {total} boxes)")
    print("If any box is off-target, rotated, or axis-swapped: STOP and fix the "
          "converter before training.")


if __name__ == "__main__":
    main()