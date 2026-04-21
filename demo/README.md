# Demo: synthetic training data

This folder holds **example label files** for training. **Synthetic images** are **not** committed to git (they are generated locally).

## What you get

| File | Purpose |
|------|---------|
| `labels.demo.yaml` | Training manifest: two sequences (`seq_a`, `seq_b`) with **inside** index ranges. Paths are **relative to the repo root**. |
| `../scripts/create_demo_data.py` | Creates `demo/synthetic/seq_a/` and `demo/synthetic/seq_b/` with colored JPEG placeholders. |

The demo uses solid colors for “outside” vs “inside” frames so a short training run can **overfit** and you can verify the pipeline end-to-end.

## One-time: generate frames

From the **repository root** (`sinus-data-processing-clinical/`):

```bash
python scripts/create_demo_data.py
```

Optional: `--output-root /other/path` and `--frames 100` (default).

## Train on the demo

Still from the repo root:

```bash
python scripts/train_io.py \
  --labels demo/labels.demo.yaml \
  --output-dir runs/demo \
  --epochs 5 \
  --batch-size 16
```

You should see `val_acc` rise on this toy data. Checkpoint: `runs/demo/best_model.pth`.

## Inference on one demo sequence

```bash
python scripts/infer_io.py \
  --checkpoint runs/demo/best_model.pth \
  --sequence-dir demo/synthetic/seq_a
```

Produces `demo/synthetic/seq_a/preds.txt` (columns: `index`, `pred`).

## Real data

For clinical sequences, copy `labels.demo.yaml` to a new YAML and set **absolute paths** to your frame folders, with `inside_chunks` you annotated. See the main `README.md` and `examples/labels.example.yaml`.
