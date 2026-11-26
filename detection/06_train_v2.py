#!/usr/bin/env python3
"""
RCShip v2 training: larger model, full augmentation, cosine LR, longer schedule.

Physically-motivated choices:
  * imgsz stays 1024. DFL reach is 16 bins x stride 32 = 512 px half-extent at
    P5, and the tallest ships are ~1024 px tall (half-extent 512). We are
    already at the limit; upscaling would push boxes beyond what the head can
    regress.
  * degrees/shear/perspective stay 0. Streak orientation is fixed by
    acquisition geometry, so rotating destroys the main structural cue.
  * mosaic is ON this time (was off in v1) as the strongest regulariser
    available, closed for the final epochs so training ends on clean tiles.
Evaluates BOTH best.pt and last.pt on the test split, since val selection is
biased toward the train-split annotation convention.
"""
import argparse
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", required=True)
    ap.add_argument("--name", default="v2")
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--resume", action="store_true")
    # augmentation
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--close-mosaic", type=int, default=15)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--fliplr", type=float, default=0.5)
    ap.add_argument("--flipud", type=float, default=0.5)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--translate", type=float, default=0.1)
    ap.add_argument("--hsv_v", type=float, default=0.4)
    ap.add_argument("--erasing", type=float, default=0.0)
    args = ap.parse_args()

    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(args.project)/".ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(Path(args.project)/".mpl"))

    from ultralytics import YOLO

    model = YOLO(args.model)
    n = sum(p.numel() for p in model.model.parameters())
    print(f"model={args.model} params={n/1e6:.2f}M imgsz={args.imgsz} "
          f"batch={args.batch} epochs={args.epochs} mosaic={args.mosaic}",
          flush=True)

    model.train(
        data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        workers=args.workers, device=args.device, project=args.project,
        name=args.name, patience=args.patience, resume=args.resume,
        exist_ok=True, seed=0, single_cls=True,
        cos_lr=True, warmup_epochs=5.0, optimizer="auto",
        # geometry: rotation-free by design
        degrees=0.0, shear=0.0, perspective=0.0,
        flipud=args.flipud, fliplr=args.fliplr,
        scale=args.scale, translate=args.translate,
        mosaic=args.mosaic, close_mosaic=args.close_mosaic, mixup=args.mixup,
        hsv_h=0.0, hsv_s=0.0, hsv_v=args.hsv_v, erasing=args.erasing,
        plots=True, val=True,
    )

    print("\n" + "="*58)
    print("test-split evaluation (best.pt and last.pt, plus TTA)")
    print("="*58)
    wd = Path(args.project)/args.name/"weights"
    for tag in ("best", "last"):
        w = wd/f"{tag}.pt"
        if not w.exists():
            print(f"  {tag}.pt missing, skipped")
            continue
        for aug in (False, True):
            try:
                m = YOLO(str(w))
                r = m.val(data=args.data, split="test", imgsz=args.imgsz,
                          batch=16, device=args.device, augment=aug,
                          conf=0.001, iou=0.7, save_json=True, plots=False,
                          project=args.project,
                          name=f"{args.name}_test_{tag}{'_tta' if aug else ''}",
                          exist_ok=True)
                print(f"  {tag}.pt {'TTA ' if aug else '    '} "
                      f"AP50={r.box.map50:.4f} AP50-95={r.box.map:.4f} "
                      f"AP75={r.box.map75:.4f} P={r.box.mp:.4f} R={r.box.mr:.4f}")
            except Exception as e:
                print(f"  {tag}.pt aug={aug} failed: {e}")


if __name__ == "__main__":
    main()
