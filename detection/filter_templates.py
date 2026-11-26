#!/usr/bin/env python3
"""Build a template-free training set. Test split is copied unchanged."""
import argparse
import collections
from pathlib import Path


def read_boxes(ld, stem):
    out = []
    p = ld/f"{stem}.txt"
    if not p.exists():
        return out
    for ln in p.read_text().splitlines():
        f = ln.split()
        if len(f) >= 5:
            out.append((round(float(f[3])*1024), round(float(f[4])*1024)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-count", type=int, default=50)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src, out = args.src.resolve(), args.out.resolve()

    cnt = collections.Counter()
    for lp in (src/"labels"/"train").glob("*.txt"):
        for b in read_boxes(src/"labels"/"train", lp.stem):
            cnt[b] += 1
    total = sum(cnt.values())
    templates = {k for k, v in cnt.items() if v >= args.min_count}

    print(f"train: {total} boxes, {len(cnt)} unique sizes, "
          f"mean {total/max(len(cnt),1):.1f} boxes per size")
    print(f"\ntemplate sizes (count >= {args.min_count}):")
    for k in sorted(templates, key=lambda x: -cnt[x]):
        print(f"   {k[0]:>4} x {k[1]:<5} {cnt[k]:>6} boxes  ({100*cnt[k]/total:.2f}%)")
    tb = sum(cnt[k] for k in templates)
    print(f"   -> {len(templates)} sizes, {tb} boxes ({100*tb/total:.1f}% of train)")

    keep, drop = {}, {}
    for split in ("train", "val"):
        ld = src/"labels"/split
        idd = src/"images"/split
        k, d = [], []
        for ip in sorted(idd.iterdir()):
            if ip.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            bs = read_boxes(ld, ip.stem)
            (d if any(b in templates for b in bs) else k).append(ip)
        keep[split], drop[split] = k, d
        n = len(k) + len(d)
        print(f"\n{split}: keep {len(k)} / drop {len(d)} of {n} "
              f"({100*len(d)/max(n,1):.1f}% dropped)")

    if args.dry_run:
        print("\ndry run, nothing written")
        return

    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        di, dl = out/"images"/split, out/"labels"/split
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        if split == "test":
            imgs = [p for p in sorted((src/"images"/"test").iterdir())
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        else:
            imgs = keep[split]
        n = 0
        for ip in imgs:
            lp = src/"labels"/split/f"{ip.stem}.txt"
            if not lp.exists():
                continue
            for s, d in ((ip, di/ip.name), (lp, dl/lp.name)):
                if not d.exists():
                    d.symlink_to(s.resolve())
            n += 1
        print(f"  wrote {split}: {n} images")

    (out/"data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "nc: 1\nnames:\n  0: ship\n")
    (out/"template_sizes.txt").write_text(
        "\n".join(f"{k[0]}x{k[1]}\t{cnt[k]}" for k in sorted(templates, key=lambda x: -cnt[x])))
    (out/"dropped_tiles.txt").write_text(
        "\n".join(f"{s}\t{p.stem}" for s in ("train", "val") for p in drop[s]))
    print(f"\nwrote {out/'data.yaml'}")


if __name__ == "__main__":
    main()