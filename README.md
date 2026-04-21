# sinus-data-processing-clinical

Train a **binary inside/outside** classifier on folders of endoscope frames (JPEG/PNG), then run **inference** and save `preds.txt` in the same two-column format as `curate_sequence` in the cadaver pipeline:

| Column | Meaning |
|--------|---------|
| 0 | Frame index (0 … N−1) in sorted order |
| 1 | Predicted class: **0 = outside**, **1 = inside** |

---

## Contents

| Path | Description |
|------|-------------|
| `io_clinical/` | Model, preprocessing, dataset, label parsing |
| `scripts/train_io.py` | Training |
| `scripts/infer_io.py` | Inference → `preds.txt` |
| `scripts/create_demo_data.py` | Generates synthetic demo frames |
| `demo/` | Demo label file + demo README |
| `examples/labels.example.yaml` | Template for **real** absolute paths |

---

## Prerequisites

- Python 3.10+ recommended  
- **GPU**: optional but much faster (CUDA). Install the matching [PyTorch + CUDA](https://pytorch.org/get-started/locally/) build **before** `pip install -r requirements.txt`, or install CPU-only PyTorch if you have no GPU.

---

## Install

```bash
cd sinus-data-processing-clinical

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# If using CUDA: install torch/torchvision from pytorch.org first, then:
pip install -r requirements.txt
```

---

## How training works (short)

1. You have **one folder per sequence** containing only **`.jpg` / `.jpeg` / `.png`** files (no subfolders).  
2. You list, in a YAML file, **which frame index ranges are “inside”**; everything else is “outside”.  
3. Indices are **0-based** and each range **`[start, end]` is inclusive** on both ends.  
4. Frames are sorted with **natural order** (e.g. `frame_2` before `frame_10`).  
5. If the YAML lists **two or more sequences**, validation uses a **sequence-level** holdout (`--val-fraction`, default 0.2). With **only one** sequence, validation falls back to a random **80/20 frame** split.

---

## Label YAML format

Minimal structure:

```yaml
sequences:
  - path: /absolute/path/to/sequence_one
    inside_chunks:
      - [0, 120]
      - [400, 900]
  - path: /absolute/path/to/sequence_two
    inside_chunks:
      - [50, 200]
```

You can use **relative** paths if you always run commands with the **repository root** as the current working directory (as in `demo/labels.demo.yaml`).

Overlapping `[start, end]` ranges are merged internally.

---

## Train

Run from the repo root (or use absolute paths in the YAML):

```bash
python scripts/train_io.py \
  --labels /path/to/labels.yaml \
  --output-dir runs/exp1
```

Common options:

| Option | Default | Notes |
|--------|---------|--------|
| `--epochs` | 30 | |
| `--batch-size` | 32 | Increase if GPU memory allows |
| `--lr` | 1e-4 | AdamW |
| `--val-fraction` | 0.2 | Fraction of **sequences** in val (≥2 sequences) |
| `--subsample` | 1 | Use every k-th frame (e.g. `2` = half the frames) |
| `--seed` | 42 | |
| `--num-workers` | 4 | DataLoader workers |
| `--no-pretrained` | off | Random init (not recommended); use same flag at inference if set |

**Output**

- `runs/exp1/best_model.pth` — best validation accuracy; contains `model_state_dict` (compatible with `infer_io.py` and the same key used in `curate_sequence` checkpoints).
- `runs/exp1/train_meta.json` — split and settings summary.

---

## Inference

One sequence folder (same file types and naming rules as training):

```bash
python scripts/infer_io.py \
  --checkpoint runs/exp1/best_model.pth \
  --sequence-dir /path/to/one_sequence_folder
```

| Option | Notes |
|--------|--------|
| `--output` | Optional path for `preds.txt` (default: `<sequence-dir>/preds.txt`) |
| `--batch-size` | Default 64 |
| `--no-pretrained` | Only if you trained with `--no-pretrained` |

---

## Preprocessing (match with cadaver `curate_sequence`)

- RGB load  
- Half-size resize (each dimension ÷ 2)  
- Center crop **224×224**  
- `ToTensor` + normalize per channel with mean **0.5** and std **0.5** (values in **[-1, 1]**)

---

## Quick demo (synthetic data)

End-to-end check without real frames:

```bash
# 1) Generate demo JPEGs under demo/synthetic/
python scripts/create_demo_data.py

# 2) Train (from repo root)
python scripts/train_io.py --labels demo/labels.demo.yaml --output-dir runs/demo --epochs 5 --batch-size 16

# 3) Inference
python scripts/infer_io.py --checkpoint runs/demo/best_model.pth --sequence-dir demo/synthetic/seq_a
```

Details: **`demo/README.md`**.

---

## Troubleshooting

- **`No images found` / empty folder** — Only **top-level** files in `sequence-dir` count; extensions must be `.jpg`/`.jpeg`/`.png`.  
- **Wrong order** — Rename frames with zero-padding (`frame_001.jpg` …) or rely on natural sort; avoid mixed extensions if sort order matters.  
- **CUDA OOM** — Lower `--batch-size` for train/infer.  
- **Val split** — Add at least **two** sequences in the YAML for a meaningful sequence-level validation.
