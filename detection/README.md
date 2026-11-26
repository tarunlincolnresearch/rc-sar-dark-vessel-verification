# RCShip-1.0 detection pipeline — HPC runbook

Ship detection in SAR **range-compressed** data. Scripts are numbered in run order.

```
setup_env.sh          run ONCE on the login node (needs internet)
01_inventory.py       audit the raw download — run before writing any other code
02_to_yolo.py         convert to YOLO format + build leak-free splits
03_contact_sheet.py   draw GT boxes on tiles; look at it with your own eyes
04_train.py           training wrapper with SAR-safe augmentation defaults
train.sbatch          SLURM job
```

## Step 0 — create the folders

Run this first, on the login node. It resolves your scratch filesystem, builds the
tree, proves both locations are writable, and writes `paths.env` that every later
step sources.

```bash
bash 00_bootstrap.sh                        # auto-detects scratch
bash 00_bootstrap.sh --scratch /lustre/$USER   # or point it explicitly
source ~/rcship/paths.env
```

Layout it creates:

```
$HOME/rcship/                 code, logs, audit reports  (backed up, quota'd)
  logs/                       SLURM stdout/stderr
  inventory_out/              audit report + histograms
  notes/                      your lab notebook
  paths.env                   generated -- source this in every shell

$SCRATCH/rcship/              everything bulky  (fast, big, NOT backed up)
  downloads/                  raw .zip from ScienceDB
  RCShip-1.0/                 unzip target
  yolo_scene/                 leak-free split      (02_to_yolo.py)
  yolo_provided/              authors' split       (02_to_yolo.py)
  runs/                       training outputs + all framework caches
  weights/                    pre-downloaded .pt checkpoints
```

The split between the two roots is deliberate: `$HOME` is backed up but small, scratch
is large but usually purged on a timer. Code and results summaries belong in the
former; datasets and checkpoints in the latter.

## Order of operations

```bash
# --- login node, once
bash 00_bootstrap.sh && source ~/rcship/paths.env
bash setup_env.sh

# --- unpack to SCRATCH, never $HOME
cd $SCRATCH
unzip ~/RCShip-1.0.zip -d RCShip-1.0
du -sh RCShip-1.0

# --- step 1: audit. Read the whole report before proceeding.
conda activate rcship
cd $HOME/rcship
python 01_inventory.py $SCRATCH/RCShip-1.0 --out inventory_out
less inventory_out/report.txt
# scp inventory_out/box_stats.png to your laptop and look at it
```

`01_inventory.py` tells you five things. Do not skip any of them:

| Section | What you're looking for |
|---|---|
| pixel format probe | `uint8` → standard pipeline. `uint16`/`float32`/complex → you must choose the amplitude scaling yourself. |
| annotation format | `voc_xml`, `yolo_txt`, or `coco_json`. If it says "could not identify", read the usage-instructions PDF from ScienceDB. |
| box statistics | median aspect ratio. Expect strongly elongated. This drives architecture choice. |
| splits | whether they shipped `ImageSets/Main/*.txt` at all |
| **leakage verdict** | whether tiles from one parent scene appear in both train and eval |

The scene-key derivation is printed at the end of that section. **Check it looks right.** If the default heuristic mis-parses RCShip's filenames, pass an explicit pattern:

```bash
python 01_inventory.py $SCRATCH/RCShip-1.0 --scene-regex '^(S1[AB]_[A-Z0-9]+_[0-9T]+)'
```

```bash
# --- step 2: convert. Build BOTH splits.
# leak-free — use this for your headline numbers
python 02_to_yolo.py $SCRATCH/RCShip-1.0 \
    --out $SCRATCH/rcship_yolo_scene --split-mode scene --ratios 0.7 0.15 0.15

# the authors' own split — use this ONLY to compare against published AP
python 02_to_yolo.py $SCRATCH/RCShip-1.0 \
    --out $SCRATCH/rcship_yolo_provided --split-mode provided
```

Images are **symlinked**, so both dataset copies cost near-zero disk.
`split_manifest.json` records the exact scene→split assignment — commit it, it *is* your experimental protocol.

```bash
# --- step 3: LOOK AT THE DATA. Non-negotiable.
python 03_contact_sheet.py $SCRATCH/rcship_yolo_scene \
    --split train --n 16 --prefer-nonempty
# add --sar-stretch if the inventory said the images are not uint8
```

Every green box must sit on a streak. If boxes are offset, axis-swapped, or floating in empty sea, the converter is wrong — fix it now. A wrong coordinate convention produces near-zero AP and gives you no diagnostic signal at all.

```bash
# --- step 4: train
mkdir -p logs
sbatch train.sbatch
squeue -u $USER
tail -f logs/rcship_*.out
```

## HPC gotchas these scripts already handle

- **Compute nodes have no internet.** `setup_env.sh` pre-downloads all checkpoints on the login node. Ultralytics also fetches `yolo11n.pt` for its AMP check at train time — that's why a copy sits in the project dir.
- **`$HOME` quota.** Torch, matplotlib, ultralytics and HF all write cache dotdirs. `train.sbatch` redirects every one of them to `$SCRATCH`.
- **Parallel filesystem metadata.** 18k small files on Lustre/GPFS will starve your GPU on `open()` calls. `train.sbatch` stages the dataset to node-local NVMe (`$SLURM_TMPDIR`) when available and rewrites `data.yaml` to match.
- **Headless plotting.** Both plotting scripts force the `Agg` backend.

## Two things you must edit before submitting

1. `train.sbatch`: partition name, account, and module names — these are site-specific. `sinfo -s` and `module avail cuda` will tell you.
2. `setup_env.sh`: the PyTorch CUDA index URL must match your driver (`nvidia-smi`).

**Always test interactively first.** Never debug via `sbatch`; the queue wait will destroy your afternoon.

```bash
salloc --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=1:00:00
# then run the body of train.sbatch by hand, with --epochs 2
```

## Experiment ladder

| Run | Config | Purpose |
|---|---|---|
| `v0_smoke` | yolo11n, `--epochs 3`, 200 images | proves the pipeline runs. Ignore the AP. |
| `v1_baseline` | yolo11s, 1024, 150 ep, provided split | comparable to published numbers |
| `v1_clean` | same, scene split | your honest baseline |
| `v2_*` | one augmentation toggled at a time | `--fliplr 0.5`, `--mosaic 0.5` |
| `v3_*` | architecture changes | strip convs, deformable conv, direction-aware IoU |

Change **one** thing per run and keep the run name descriptive. `split_manifest.json` plus the run name should be enough to reconstruct any result six months later.

## Metrics to report

AP50 and AP50:95 for comparability — but also report **range-direction and azimuth-direction centre error separately**. Azimuth imprecision is inherent to the range-compressed domain (the signal is defocused in azimuth by construction), so a single isotropic IoU metric penalises physics rather than your model and hides real improvements. And if you're claiming the on-board real-time use case, report params, GFLOPs, and FPS measured on the hardware you're claiming for.