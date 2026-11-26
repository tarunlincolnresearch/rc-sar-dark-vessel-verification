#!/usr/bin/env python3
"""
04_train.py -- ultralytics training wrapper with augmentation defaults that are
physically valid for the SAR range-compressed domain.

Why a wrapper instead of the `yolo` CLI: the default augmentation recipe is tuned
for natural images and several of its transforms are actively WRONG here. In the
range-compressed domain a ship is a near-vertical streak whose orientation is
fixed by acquisition geometry, so rotation/shear/perspective destroy the only
structural cue the network has. This script disables them by default.

Usage:
    python 04_train.py --data $SCRATCH/rcship_yolo_scene/data.yaml \
        --model yolo11s.pt --imgsz 1024 --epochs 150 --batch 8 --name v1_baseline

    # ablate an augmentation
    python 04_train.py ... --fliplr 0.5 --name v2_rangeflip
    python 04_train.py ... --mosaic 0.5 --name v3_mosaic
"""

import argparse
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", default="runs_rcship")
    ap.add_argument("--name", default="exp")
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fraction", type=float, default=1.0)

    # --- augmentation: SAR-safe defaults, all overridable for ablation ---
    ap.add_argument("--degrees", type=float, default=0.0,
                    help="rotation. KEEP 0: streak orientation is set by geometry")
    ap.add_argument("--shear", type=float, default=0.0, help="KEEP 0, same reason")
    ap.add_argument("--perspective", type=float, default=0.0, help="KEEP 0")
    ap.add_argument("--flipud", type=float, default=0.5,
                    help="azimuth flip: physically benign, safe to use")
    ap.add_argument("--fliplr", type=float, default=0.0,
                    help="range flip: reverses near/far range. ABLATE, don't assume")
    ap.add_argument("--mosaic", type=float, default=0.0,
                    help="stitches tiles -> fake range discontinuities. ABLATE")
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=0.3)
    ap.add_argument("--translate", type=float, default=0.1)
    ap.add_argument("--hsv_h", type=float, default=0.0, help="no colour in SAR")
    ap.add_argument("--hsv_s", type=float, default=0.0)
    ap.add_argument("--hsv_v", type=float, default=0.3, help="amplitude jitter: useful")
    args = ap.parse_args()

    # keep every cache/config inside the job so nothing lands in a quota'd $HOME
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mpl"))
    os.environ.setdefault("WANDB_MODE", "offline")

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        workers=args.workers, device=args.device, project=args.project,
        name=args.name, patience=args.patience, resume=args.resume,
        fraction=args.fraction,
        exist_ok=True, seed=0, deterministic=False,
        # rect=False keeps square letterboxing; single_cls since RCShip is one class
        single_cls=True,
        degrees=args.degrees, shear=args.shear, perspective=args.perspective,
        flipud=args.flipud, fliplr=args.fliplr, mosaic=args.mosaic, mixup=args.mixup,
        scale=args.scale, translate=args.translate,
        hsv_h=args.hsv_h, hsv_s=args.hsv_s, hsv_v=args.hsv_v,
        plots=True, val=True,
    )

    # final eval on the held-out test split, reported separately from val
    try:
        m = model.val(data=args.data, split="test", imgsz=args.imgsz,
                      batch=args.batch, device=args.device,
                      project=args.project, name=f"{args.name}_test", exist_ok=True)
        print(f"\nTEST  AP50={m.box.map50:.4f}  AP50-95={m.box.map:.4f}  "
              f"P={m.box.mp:.4f}  R={m.box.mr:.4f}")
    except Exception as e:  # noqa: BLE001
        print(f"test-split eval skipped: {e}")


if __name__ == "__main__":
    main()