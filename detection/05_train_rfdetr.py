#!/usr/bin/env python3
"""Train RF-DETR on RCShip-1.0 (COCO-format dataset from to_coco.py)."""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="dir with train/ valid/ test/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="medium",
                    choices=["nano", "small", "medium", "large"])
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--no-early-stop", dest="early", action="store_false", default=True)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    if args.resolution % 32:
        raise SystemExit(f"resolution {args.resolution} is not a multiple of 32")

    ds = Path(args.dataset)
    for s in ("train", "valid", "test"):
        j = ds/s/"_annotations.coco.json"
        if not j.exists():
            raise SystemExit(f"missing {j}")

    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge
    cls = {"nano": RFDETRNano, "small": RFDETRSmall,
           "medium": RFDETRMedium, "large": RFDETRLarge}[args.model]

    print(f"model={cls.__name__} res={args.resolution} "
          f"batch={args.batch}x{args.accum}={args.batch*args.accum} "
          f"epochs={args.epochs}", flush=True)

    model = cls()
    kw = dict(
        dataset_dir=str(ds),
        output_dir=args.out,
        resolution=args.resolution,
        epochs=args.epochs,
        batch_size=args.batch,
        grad_accum_steps=args.accum,
        lr=args.lr,
        num_workers=args.workers,
        early_stopping=args.early,
        early_stopping_patience=args.patience,
        early_stopping_use_ema=True,
        checkpoint_interval=5,
        run_test=True,
        class_names=["ship"],
        tensorboard=True,
        seed=0,
        device="cuda",
    )
    if args.resume:
        kw["resume"] = args.resume
    model.train(**kw)
    print(f"\ndone. checkpoints and metrics.csv in {args.out}")


if __name__ == "__main__":
    main()
