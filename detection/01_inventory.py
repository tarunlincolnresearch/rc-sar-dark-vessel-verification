#!/usr/bin/env python3
"""
01_inventory.py -- Audit an unknown object-detection dataset BEFORE writing a dataloader.

Answers, in one pass:
  1. What file types / directory layout exist?
  2. What is the pixel format (dtype, dynamic range, channels)?
  3. What annotation format is it (VOC XML / YOLO txt / COCO json)?
  4. What do the bounding boxes look like (w, h, aspect ratio distribution)?
  5. Are the provided train/val/test splits leaking tiles from the same parent scene?

Usage:
    python 01_inventory.py /path/to/RCShip-1.0
    python 01_inventory.py /path/to/RCShip-1.0 --scene-regex '^(S1[AB]_[^_]+_[^_]+)'

Outputs (into --out, default ./inventory_out):
    report.json           machine-readable summary
    report.txt            human-readable summary (same content, read this one)
    box_stats.png         histograms of width / height / aspect ratio / area
"""

import argparse
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
RAW_EXTS = {".npy", ".mat", ".raw", ".dat", ".bin"}
ANN_EXTS = {".xml", ".txt", ".json", ".csv"}

# Tile-index suffixes we strip to recover the parent scene name.
# e.g. "S1A_IW_SLC_20200101T0000_0003_0012" -> "S1A_IW_SLC_20200101T0000"
DEFAULT_TILE_SUFFIX = re.compile(r"(?:[_\-]\d+)+$")


# ----------------------------------------------------------------------------- helpers
def scene_key(stem: str, regex: "re.Pattern | None") -> str:
    """Recover the parent large-scene identifier from a sub-image filename."""
    if regex is not None:
        m = regex.match(stem)
        if m:
            return m.group(1) if m.groups() else m.group(0)
        return stem
    stripped = DEFAULT_TILE_SUFFIX.sub("", stem)
    return stripped if stripped else stem


def human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


# ----------------------------------------------------------------------------- 1. tree
def walk_tree(root: Path):
    ext_counter = Counter()
    ext_bytes = Counter()
    dir_counter = Counter()
    files_by_ext = defaultdict(list)
    total = 0

    for dirpath, _dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        if filenames:
            dir_counter[str(d.relative_to(root)) or "."] = len(filenames)
        for fn in filenames:
            p = d / fn
            ext = p.suffix.lower()
            ext_counter[ext] += 1
            try:
                ext_bytes[ext] += p.stat().st_size
            except OSError:
                pass
            # keep at most 5000 paths per extension so memory stays flat
            if len(files_by_ext[ext]) < 5000:
                files_by_ext[ext].append(p)
            total += 1

    return ext_counter, ext_bytes, dir_counter, files_by_ext, total


# ----------------------------------------------------------------------------- 2. pixels
def probe_image(p: Path) -> dict:
    """Report the real dtype and dynamic range. This decides your normalisation."""
    info = {"path": str(p), "ext": p.suffix.lower()}
    ext = p.suffix.lower()
    try:
        if ext == ".npy":
            a = np.load(p, mmap_mode="r")
            a = np.asarray(a)
        elif ext == ".mat":
            try:
                from scipy.io import loadmat
                md = loadmat(p)
                keys = [k for k in md if not k.startswith("__")]
                info["mat_keys"] = keys
                a = np.asarray(md[keys[0]]) if keys else None
            except Exception as e:  # noqa: BLE001
                info["error"] = f"scipy needed for .mat: {e}"
                return info
        else:
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None
            with Image.open(p) as im:
                info["pil_mode"] = im.mode
                info["size_wh"] = list(im.size)
                a = np.asarray(im)

        if a is None:
            return info
        info["shape"] = list(a.shape)
        info["dtype"] = str(a.dtype)
        info["is_complex"] = bool(np.iscomplexobj(a))
        mag = np.abs(a) if np.iscomplexobj(a) else a
        mag = mag.astype(np.float64, copy=False)
        finite = mag[np.isfinite(mag)]
        if finite.size:
            info["min"] = float(finite.min())
            info["max"] = float(finite.max())
            info["mean"] = float(finite.mean())
            info["p1"] = float(np.percentile(finite, 1))
            info["p99"] = float(np.percentile(finite, 99))
            info["frac_zero"] = float((finite == 0).mean())
    except Exception as e:  # noqa: BLE001
        info["error"] = repr(e)
    return info


# ----------------------------------------------------------------------------- 3/4. annotations
def sniff_yolo_txt(p: Path) -> bool:
    """A YOLO label file is >=1 line of 5 numbers, all of cols 1..4 in [0,1]."""
    try:
        lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    except Exception:  # noqa: BLE001
        return False
    if not lines:
        return False
    for ln in lines[:20]:
        parts = ln.split()
        if len(parts) < 5:
            return False
        try:
            vals = [float(x) for x in parts[:5]]
        except ValueError:
            return False
        if not all(0.0 <= v <= 1.0 for v in vals[1:5]):
            return False
    return True


def parse_voc(p: Path):
    """-> (image_stem, width, height, [(cls, xmin, ymin, xmax, ymax), ...])"""
    root = ET.parse(p).getroot()
    size = root.find("size")
    W = int(float(size.findtext("width"))) if size is not None else None
    H = int(float(size.findtext("height"))) if size is not None else None
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "unknown").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            xmin = float(bb.findtext("xmin")); ymin = float(bb.findtext("ymin"))
            xmax = float(bb.findtext("xmax")); ymax = float(bb.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        boxes.append((name, xmin, ymin, xmax, ymax))
    return p.stem, W, H, boxes


def parse_yolo(p: Path, W=None, H=None):
    boxes = []
    for ln in p.read_text().splitlines():
        parts = ln.split()
        if len(parts) < 5:
            continue
        cls, cx, cy, w, h = parts[0], *(float(x) for x in parts[1:5])
        if W and H:
            boxes.append((cls, (cx - w / 2) * W, (cy - h / 2) * H,
                          (cx + w / 2) * W, (cy + h / 2) * H))
        else:  # normalised units
            boxes.append((cls, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return p.stem, W, H, boxes


def parse_coco(p: Path):
    d = json.loads(p.read_text())
    if not isinstance(d, dict) or "annotations" not in d:
        return None
    imgs = {im["id"]: im for im in d.get("images", [])}
    cats = {c["id"]: c.get("name", str(c["id"])) for c in d.get("categories", [])}
    per_image = defaultdict(list)
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        per_image[a["image_id"]].append((cats.get(a.get("category_id"), "?"),
                                        x, y, x + w, y + h))
    out = []
    for iid, im in imgs.items():
        out.append((Path(im.get("file_name", str(iid))).stem,
                    im.get("width"), im.get("height"), per_image.get(iid, [])))
    return out


# ----------------------------------------------------------------------------- 5. splits
def find_split_files(root: Path):
    """Look for ImageSets/Main/{train,val,test}.txt or any train.txt/val.txt/test.txt."""
    splits = {}
    for name in ("train", "trainval", "val", "valid", "validation", "test"):
        for cand in list(root.rglob(f"{name}.txt")) + list(root.rglob(f"{name}.list")):
            if "ImageSets" in cand.parts or cand.parent.name.lower() in {
                "main", "imagesets", "splits", "."
            } or cand.parent == root:
                try:
                    stems = [Path(l.strip().split()[0]).stem
                             for l in cand.read_text().splitlines() if l.strip()]
                except Exception:  # noqa: BLE001
                    continue
                if stems:
                    splits.setdefault(name, {"file": str(cand), "stems": stems})
                    break
    return splits


def infer_splits_from_dirs(root: Path, img_paths):
    """Fallback: images living under a directory literally called train/val/test."""
    splits = defaultdict(list)
    for p in img_paths:
        parts = [x.lower() for x in p.relative_to(root).parts]
        for name in ("train", "val", "valid", "validation", "test", "trainval"):
            if name in parts:
                splits[name].append(p.stem)
                break
    return {k: {"file": "<inferred from directory names>", "stems": v}
            for k, v in splits.items()}


def leakage_report(splits, regex):
    """Does any parent scene appear in more than one split?"""
    scene_to_splits = defaultdict(set)
    per_split_scenes = {}
    for name, d in splits.items():
        scenes = {scene_key(s, regex) for s in d["stems"]}
        per_split_scenes[name] = scenes
        for sc in scenes:
            scene_to_splits[sc].add(name)

    train_like = {"train", "trainval"}
    eval_like = {"val", "valid", "validation", "test"}
    offenders = {sc: sorted(v) for sc, v in scene_to_splits.items()
                 if (set(v) & train_like) and (set(v) & eval_like)}

    return {
        "n_scenes_total": len(scene_to_splits),
        "scenes_per_split": {k: len(v) for k, v in per_split_scenes.items()},
        "n_scenes_in_both_train_and_eval": len(offenders),
        "example_leaking_scenes": dict(list(offenders.items())[:15]),
        "verdict": ("SCENE-LEVEL SPLIT (clean)" if not offenders
                    else "SUB-IMAGE-LEVEL SPLIT -- tiles from the same parent scene "
                         "appear in both train and eval. Test AP will be optimistic."),
    }


# ----------------------------------------------------------------------------- plots
def plot_box_stats(ws, hs, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless: mandatory on a compute node
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        return f"matplotlib unavailable ({e}); skipped plot"

    ws = np.asarray(ws, float); hs = np.asarray(hs, float)
    ok = (ws > 0) & (hs > 0)
    ws, hs = ws[ok], hs[ok]
    if ws.size == 0:
        return "no valid boxes to plot"
    ar = hs / ws
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, data, title, logx in (
        (axes[0, 0], ws, "box width (px, range dim if x=range)", False),
        (axes[0, 1], hs, "box height (px, azimuth dim if y=azimuth)", False),
        (axes[1, 0], ar, "aspect ratio  height / width", True),
        (axes[1, 1], ws * hs, "box area (px^2)", True),
    ):
        ax.hist(data, bins=80)
        ax.set_title(title, fontsize=10)
        if logx:
            ax.set_xscale("log")
        ax.grid(alpha=.3)
    fig.suptitle("RCShip box statistics -- drives your anchor / head design", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return str(out_png)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("inventory_out"))
    ap.add_argument("--scene-regex", default=None,
                    help="regex whose group(1) is the parent scene id; "
                         "default strips trailing _<digits> tile indices")
    ap.add_argument("--max-ann", type=int, default=25000,
                    help="cap on annotation files parsed for box stats")
    ap.add_argument("--sample-images", type=int, default=6)
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"not a directory: {root}")
    args.out.mkdir(parents=True, exist_ok=True)
    regex = re.compile(args.scene_regex) if args.scene_regex else None

    rep = {"root": str(root)}
    L = []  # text report lines

    def say(s=""):
        L.append(s)
        print(s)

    say(f"=== dataset inventory: {root}")

    # 1. tree ----------------------------------------------------------------
    ext_c, ext_b, dir_c, by_ext, total = walk_tree(root)
    rep["n_files_total"] = total
    rep["extensions"] = {k or "<none>": {"count": v, "bytes": ext_b[k]}
                         for k, v in ext_c.most_common()}
    rep["dirs_with_file_counts"] = dict(sorted(dir_c.items(), key=lambda kv: -kv[1])[:60])

    say(f"\n-- {total} files")
    say(f"{'ext':<10}{'count':>10}{'size':>12}")
    for e, n in ext_c.most_common(20):
        say(f"{(e or '<none>'):<10}{n:>10}{human_bytes(ext_b[e]):>12}")
    say("\n-- directories by file count (top 25)")
    for d, n in sorted(dir_c.items(), key=lambda kv: -kv[1])[:25]:
        say(f"  {n:>8}  {d}")

    img_paths = [p for e, ps in by_ext.items() if e in IMG_EXTS for p in ps]
    raw_paths = [p for e, ps in by_ext.items() if e in RAW_EXTS for p in ps]
    rep["n_image_files_sampled"] = len(img_paths)
    rep["n_raw_array_files_sampled"] = len(raw_paths)

    # 2. pixels --------------------------------------------------------------
    say("\n-- pixel format probe (THIS DECIDES YOUR NORMALISATION)")
    random.seed(0)
    probes = random.sample(img_paths + raw_paths,
                           min(args.sample_images, len(img_paths + raw_paths))) \
        if (img_paths or raw_paths) else []
    rep["image_probes"] = []
    for p in probes:
        info = probe_image(p)
        rep["image_probes"].append(info)
        say(f"  {p.relative_to(root)}")
        say(f"    " + "  ".join(f"{k}={info[k]}" for k in
                                ("pil_mode", "dtype", "shape", "is_complex",
                                 "min", "max", "p1", "p99", "frac_zero", "error")
                                if k in info))
    dtypes = {i.get("dtype") for i in rep["image_probes"] if "dtype" in i}
    if dtypes and dtypes <= {"uint8"}:
        say("    => plain 8-bit imagery: standard CV pipeline is fine.")
    elif dtypes:
        say("    => NOT 8-bit. You must choose the amplitude scaling yourself "
            "(log-magnitude + 1st/99th percentile clip is the usual SAR default).")

    # 3. annotation format ---------------------------------------------------
    say("\n-- annotation format")
    xmls, txts, jsons = by_ext.get(".xml", []), by_ext.get(".txt", []), by_ext.get(".json", [])
    fmt, records = None, []

    if xmls:
        try:
            _ = parse_voc(xmls[0])
            fmt = "voc_xml"
            say(f"  PASCAL VOC XML detected ({ext_c['.xml']} files)")
            say("  --- raw first annotation ---")
            for ln in xmls[0].read_text().splitlines()[:30]:
                say("    " + ln)
        except Exception as e:  # noqa: BLE001
            say(f"  .xml present but not VOC-parseable: {e!r}")

    if fmt is None and txts:
        yolo_like = [p for p in txts[:200] if sniff_yolo_txt(p)]
        if len(yolo_like) >= max(3, 0.3 * min(len(txts), 200)):
            fmt = "yolo_txt"
            say(f"  YOLO txt detected ({ext_c['.txt']} files) -- already in "
                "training format, no conversion needed")
            say("  --- raw first annotation ---")
            for ln in yolo_like[0].read_text().splitlines()[:10]:
                say("    " + ln)

    if fmt is None:
        for jp in jsons[:20]:
            try:
                out = parse_coco(jp)
            except Exception:  # noqa: BLE001
                continue
            if out:
                fmt = "coco_json"
                records = out
                say(f"  COCO json detected: {jp.relative_to(root)} ({len(out)} images)")
                break

    if fmt is None:
        say("  !! could not identify an annotation format. Inspect the directory "
            "listing above by hand and check the usage-instructions PDF.")
    rep["annotation_format"] = fmt

    # 4. box statistics ------------------------------------------------------
    ws, hs, classes, n_empty, per_img_counts = [], [], Counter(), 0, []
    if fmt == "voc_xml":
        for p in xmls[: args.max_ann]:
            try:
                _s, W, H, boxes = parse_voc(p)
            except Exception:  # noqa: BLE001
                continue
            records.append((_s, W, H, boxes))
    elif fmt == "yolo_txt":
        # need image dims; assume all tiles share the probed size
        WH = next((i.get("size_wh") for i in rep["image_probes"] if i.get("size_wh")), None)
        W0, H0 = (WH if WH else (None, None))
        for p in txts[: args.max_ann]:
            if not sniff_yolo_txt(p) and p.stat().st_size > 0:
                continue
            try:
                records.append(parse_yolo(p, W0, H0))
            except Exception:  # noqa: BLE001
                continue

    for _s, _W, _H, boxes in records:
        per_img_counts.append(len(boxes))
        if not boxes:
            n_empty += 1
        for name, x0, y0, x1, y1 in boxes:
            classes[name] += 1
            ws.append(x1 - x0)
            hs.append(y1 - y0)

    rep["n_annotation_files_parsed"] = len(records)
    rep["n_boxes"] = len(ws)
    rep["classes"] = dict(classes.most_common())
    rep["n_images_with_zero_boxes"] = n_empty

    if ws:
        wa, ha = np.asarray(ws, float), np.asarray(hs, float)
        ar = np.divide(ha, wa, out=np.zeros_like(ha), where=wa > 0)
        def pct(a):
            return {f"p{q}": round(float(np.percentile(a, q)), 2)
                    for q in (1, 5, 25, 50, 75, 95, 99)}
        rep["box_width_px"] = pct(wa)
        rep["box_height_px"] = pct(ha)
        rep["box_aspect_h_over_w"] = pct(ar[ar > 0])
        say(f"\n-- boxes: {len(ws)} across {len(records)} annotation files")
        say(f"   classes: {dict(classes.most_common(10))}")
        say(f"   images with ZERO boxes (usable as negatives): {n_empty}"
            f" ({100*n_empty/max(1,len(records)):.1f}%)")
        say(f"   boxes/image  mean={np.mean(per_img_counts):.2f} "
            f"max={max(per_img_counts) if per_img_counts else 0}")
        say(f"   width  px  {rep['box_width_px']}")
        say(f"   height px  {rep['box_height_px']}")
        say(f"   aspect h/w {rep['box_aspect_h_over_w']}")
        med_ar = float(np.median(ar[ar > 0]))
        say(f"   => median aspect ratio {med_ar:.2f}. "
            + ("Strongly elongated: re-cluster anchors, prefer anchor-free heads, "
               "and try strip (k x 1) convolutions."
               if med_ar > 2.5 or med_ar < 0.4 else
               "Near-isotropic: standard detector priors are probably fine."))
        rep["box_stats_png"] = plot_box_stats(ws, hs, args.out / "box_stats.png")
        say(f"   histograms -> {rep['box_stats_png']}")
    else:
        say("\n-- no boxes parsed; fix the annotation format detection first")

    # 5. splits + leakage ----------------------------------------------------
    say("\n-- splits and scene leakage")
    splits = find_split_files(root)
    if not splits:
        splits = infer_splits_from_dirs(root, img_paths)
    if splits:
        for k, v in splits.items():
            say(f"  {k:<12} {len(v['stems']):>7} entries   ({v['file']})")
        lk = leakage_report(splits, regex)
        rep["splits"] = {k: {"file": v["file"], "n": len(v["stems"])}
                         for k, v in splits.items()}
        rep["leakage"] = lk
        say(f"  distinct parent scenes: {lk['n_scenes_total']}")
        say(f"  scenes per split: {lk['scenes_per_split']}")
        say(f"  scenes in BOTH train and eval: {lk['n_scenes_in_both_train_and_eval']}")
        say(f"  VERDICT: {lk['verdict']}")
        if lk["example_leaking_scenes"]:
            say("  examples: " + ", ".join(
                f"{k}->{v}" for k, v in list(lk['example_leaking_scenes'].items())[:5]))
        # show how scene keys were derived so the user can sanity-check the regex
        ex = next(iter(splits.values()))["stems"][:5]
        say("  scene-key derivation check (verify these look right!):")
        for s in ex:
            say(f"    {s}  ->  {scene_key(s, regex)}")
    else:
        rep["splits"] = {}
        say("  !! no split files found. You will need to build your own splits "
            "(use 02_to_yolo.py --make-split scene).")

    # write ------------------------------------------------------------------
    (args.out / "report.json").write_text(json.dumps(rep, indent=2, default=str))
    (args.out / "report.txt").write_text("\n".join(L))
    say(f"\nwrote {args.out/'report.json'} and {args.out/'report.txt'}")


if __name__ == "__main__":
    main()