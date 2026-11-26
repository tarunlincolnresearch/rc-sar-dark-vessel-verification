#!/usr/bin/env python3
"""
02_to_yolo.py -- convert RCShip-1.0 to a YOLO-format dataset directory.

Handles PASCAL VOC XML or COCO json input. Images are SYMLINKED, not copied,
so this costs ~0 bytes of your HPC quota even for a 20k-image dataset.

Split modes:
  --split-mode provided   use the dataset's own ImageSets/Main/{train,val,test}.txt
  --split-mode scene      GROUPED split: whole parent scenes go to one split only.
                          This is the leak-free protocol. Use this for your real numbers.
  --split-mode random     shuffle sub-images (leaky; only for reproducing papers)

Examples:
    # leak-free 70/15/15 scene-level split
    python 02_to_yolo.py $DATA/RCShip-1.0 --out $SCRATCH/rcship_yolo_scene \
        --split-mode scene --ratios 0.7 0.15 0.15

    # reproduce whatever the authors shipped
    python 02_to_yolo.py $DATA/RCShip-1.0 --out $SCRATCH/rcship_yolo_provided \
        --split-mode provided

Produces:
    <out>/images/{train,val,test}/*.png      (symlinks)
    <out>/labels/{train,val,test}/*.txt      (YOLO: cls cx cy w h, normalised)
    <out>/data.yaml                          (feed this to ultralytics)
    <out>/split_manifest.json                (exact scene->split mapping, for your paper)
"""

import argparse
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
DEFAULT_TILE_SUFFIX = re.compile(r"(?:[_\-]\d+)+$")


def scene_key(stem, regex=None):
    if regex is not None:
        m = regex.match(stem)
        if m:
            return m.group(1) if m.groups() else m.group(0)
        return stem
    s = DEFAULT_TILE_SUFFIX.sub("", stem)
    return s or stem


def index_images(root: Path):
    """stem -> image path. Warns on duplicate stems, which break stem-based matching."""
    out, dupes = {}, []
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXTS and p.is_file():
            if p.stem in out:
                dupes.append(p.stem)
            out[p.stem] = p
    if dupes:
        print(f"WARNING: {len(dupes)} duplicate image stems (e.g. {dupes[:3]}). "
              "Stem-based label matching may be wrong -- check the layout.",
              file=sys.stderr)
    return out


def load_voc(root: Path, img_index):
    """-> {stem: (W, H, [(cls_name, x0, y0, x1, y1), ...])}"""
    recs = {}
    xmls = [p for p in root.rglob("*.xml") if p.is_file()]
    for p in xmls:
        try:
            r = ET.parse(p).getroot()
        except ET.ParseError:
            continue
        size = r.find("size")
        W = H = None
        if size is not None:
            try:
                W = int(float(size.findtext("width")))
                H = int(float(size.findtext("height")))
            except (TypeError, ValueError):
                pass
        if not W or not H:  # fall back to reading the image header
            ip = img_index.get(p.stem)
            if ip is None:
                continue
            from PIL import Image
            with Image.open(ip) as im:
                W, H = im.size
        boxes = []
        for obj in r.findall("object"):
            name = (obj.findtext("name") or "ship").strip()
            bb = obj.find("bndbox")
            if bb is None:
                continue
            try:
                x0 = float(bb.findtext("xmin")); y0 = float(bb.findtext("ymin"))
                x1 = float(bb.findtext("xmax")); y1 = float(bb.findtext("ymax"))
            except (TypeError, ValueError):
                continue
            boxes.append((name, x0, y0, x1, y1))
        recs[p.stem] = (W, H, boxes)
    print(f"parsed {len(recs)} VOC xml files")
    return recs


def load_coco(json_path: Path):
    d = json.loads(json_path.read_text())
    cats = {c["id"]: c.get("name", str(c["id"])) for c in d.get("categories", [])}
    per = defaultdict(list)
    for a in d.get("annotations", []):
        if a.get("iscrowd"):
            continue
        x, y, w, h = a["bbox"]
        per[a["image_id"]].append((cats.get(a.get("category_id"), "ship"),
                                   x, y, x + w, y + h))
    recs = {}
    for im in d.get("images", []):
        recs[Path(im["file_name"]).stem] = (im.get("width"), im.get("height"),
                                            per.get(im["id"], []))
    print(f"parsed {len(recs)} images from COCO json")
    return recs


def read_provided_splits(root: Path):
    aliases = {"train": "train", "trainval": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test"}
    splits = defaultdict(list)
    for name, target in aliases.items():
        for cand in root.rglob(f"{name}.txt"):
            parts_lower = {x.lower() for x in cand.parts}
            if "imagesets" in parts_lower or "main" in parts_lower or cand.parent == root:
                stems = [Path(l.strip().split()[0]).stem
                         for l in cand.read_text().splitlines() if l.strip()]
                if stems:
                    splits[target].extend(stems)
                    print(f"  {name}.txt -> {target}: {len(stems)} entries ({cand})")
                break
    # de-dup while preserving order
    return {k: list(dict.fromkeys(v)) for k, v in splits.items()}


def grouped_split(stems, regex, ratios, seed):
    """Assign whole parent scenes to a single split. This is the leak-free protocol."""
    by_scene = defaultdict(list)
    for s in stems:
        by_scene[scene_key(s, regex)].append(s)
    scenes = sorted(by_scene)
    rng = random.Random(seed)
    rng.shuffle(scenes)
    n = len(scenes)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    parts = {"train": scenes[:n_tr],
             "val": scenes[n_tr:n_tr + n_va],
             "test": scenes[n_tr + n_va:]}
    out = {k: [s for sc in v for s in by_scene[sc]] for k, v in parts.items()}
    print(f"  scene-level split over {n} scenes: "
          + ", ".join(f"{k}={len(v)} scenes / {len(out[k])} tiles"
                      for k, v in parts.items()))
    return out, parts


def random_split(stems, ratios, seed):
    stems = list(stems)
    random.Random(seed).shuffle(stems)
    n = len(stems)
    a, b = int(round(ratios[0] * n)), int(round((ratios[0] + ratios[1]) * n))
    return {"train": stems[:a], "val": stems[a:b], "test": stems[b:]}, None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split-mode", choices=("provided", "scene", "random"),
                    default="scene")
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.7, 0.15, 0.15])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scene-regex", default=None)
    ap.add_argument("--coco-json", type=Path, default=None,
                    help="explicit COCO annotation file (skips VOC parsing)")
    ap.add_argument("--classes", nargs="*", default=["ship"],
                    help="class order; names not listed are mapped to index 0")
    ap.add_argument("--copy", action="store_true",
                    help="copy images instead of symlinking (usually unnecessary)")
    ap.add_argument("--keep-empty", action="store_true", default=True,
                    help="keep zero-box tiles as background negatives (recommended)")
    ap.add_argument("--drop-empty", dest="keep_empty", action="store_false")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    out = args.out.expanduser().resolve()
    regex = re.compile(args.scene_regex) if args.scene_regex else None
    cls_index = {c: i for i, c in enumerate(args.classes)}

    print(f"indexing images under {root} ...")
    img_index = index_images(root)
    print(f"  {len(img_index)} images")
    if not img_index:
        sys.exit("no images found -- check the path")

    recs = load_coco(args.coco_json) if args.coco_json else load_voc(root, img_index)
    if not recs:
        sys.exit("no annotations parsed. Run 01_inventory.py and check the format.")

    usable = [s for s in recs if s in img_index]
    print(f"  {len(usable)} images have matching annotations")
    if not args.keep_empty:
        usable = [s for s in usable if recs[s][2]]
        print(f"  {len(usable)} after dropping zero-box tiles")

    # ---- splits
    print(f"building splits (mode={args.split_mode}) ...")
    scene_parts = None
    if args.split_mode == "provided":
        splits = read_provided_splits(root)
        if not splits:
            sys.exit("no ImageSets split files found; use --split-mode scene")
        known = set(usable)
        splits = {k: [s for s in v if s in known] for k, v in splits.items()}
        if not splits.get("val"):  # carve a val set out of train, grouped by scene
            tr = splits["train"]
            sub, _ = grouped_split(tr, regex, [0.85, 0.15, 0.0], args.seed)
            splits["train"], splits["val"] = sub["train"], sub["val"]
            print("  no val split provided -> carved 15% of train off by scene")
    elif args.split_mode == "scene":
        splits, scene_parts = grouped_split(usable, regex, args.ratios, args.seed)
    else:
        splits, _ = random_split(usable, args.ratios, args.seed)

    # ---- leakage audit of whatever we ended up with
    scene_of = {s: scene_key(s, regex) for s in usable}
    tr_sc = {scene_of[s] for s in splits.get("train", [])}
    ev_sc = {scene_of[s] for s in splits.get("val", []) + splits.get("test", [])}
    overlap = tr_sc & ev_sc
    print(f"  scene overlap train<->eval: {len(overlap)} "
          + ("(CLEAN)" if not overlap else "(LEAKY -- expect optimistic AP)"))

    # ---- write
    n_boxes = defaultdict(int)
    n_empty = defaultdict(int)
    for split, stems in splits.items():
        if not stems:
            continue
        idir = out / "images" / split
        ldir = out / "labels" / split
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        for s in stems:
            src = img_index[s]
            dst = idir / src.name
            if not dst.exists():
                if args.copy:
                    import shutil
                    shutil.copy2(src, dst)
                else:
                    dst.symlink_to(src)
            W, H, boxes = recs[s]
            lines = []
            for name, x0, y0, x1, y1 in boxes:
                x0, x1 = sorted((max(0.0, x0), min(float(W), x1)))
                y0, y1 = sorted((max(0.0, y0), min(float(H), y1)))
                bw, bh = x1 - x0, y1 - y0
                if bw <= 1e-6 or bh <= 1e-6:
                    continue
                ci = cls_index.get(name, 0)
                lines.append(f"{ci} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} "
                             f"{bw/W:.6f} {bh/H:.6f}")
            (ldir / f"{s}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_boxes[split] += len(lines)
            n_empty[split] += (len(lines) == 0)

    yaml = [f"path: {out}", "train: images/train", "val: images/val"]
    if splits.get("test"):
        yaml.append("test: images/test")
    yaml += ["nc: %d" % len(args.classes), "names:"]
    yaml += [f"  {i}: {c}" for i, c in enumerate(args.classes)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")

    manifest = {
        "source_root": str(root),
        "split_mode": args.split_mode,
        "ratios": args.ratios,
        "seed": args.seed,
        "scene_regex": args.scene_regex,
        "classes": args.classes,
        "counts": {k: {"images": len(v), "boxes": n_boxes[k], "empty": n_empty[k]}
                   for k, v in splits.items() if v},
        "scene_overlap_train_eval": sorted(overlap),
        "scenes_per_split": ({k: sorted(v) for k, v in scene_parts.items()}
                             if scene_parts else None),
        "stems_per_split": {k: sorted(v) for k, v in splits.items() if v},
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2))

    print("\ndone.")
    for k, v in manifest["counts"].items():
        print(f"  {k:<6} {v['images']:>7} imgs  {v['boxes']:>7} boxes  "
              f"{v['empty']:>6} empty")
    print(f"\n  {out/'data.yaml'}   <- pass this to ultralytics")
    print(f"  {out/'split_manifest.json'}   <- commit this, it defines your protocol")


if __name__ == "__main__":
    main()