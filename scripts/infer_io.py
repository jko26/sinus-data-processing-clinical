#!/usr/bin/env python3
"""
Run IO classifier on one sequence folder; write preds.txt (same format as curate_sequence):
column 0 = frame index, column 1 = predicted class (0=outside, 1=inside).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from io_clinical.model import build_resnet34_io
from io_clinical.paths import list_sequence_images
from io_clinical.preprocess import build_eval_transform, preprocess_frame


@torch.no_grad()
def run_inference(
    img_paths: list[Path],
    model: nn.Module,
    device: torch.device,
    transform,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    preds: list[int] = []
    for start in tqdm(range(0, len(img_paths), batch_size), desc="inference"):
        end = min(len(img_paths), start + batch_size)
        batch_tensors = []
        for p in img_paths[start:end]:
            batch_tensors.append(preprocess_frame(p, transform))
        xb = torch.stack(batch_tensors, dim=0).to(device, non_blocking=True)
        logits = model(xb)
        pr = logits.argmax(dim=1).cpu().numpy()
        preds.extend(pr.tolist())
    return np.array(preds, dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description="IO inference -> preds.txt")
    ap.add_argument("--checkpoint", required=True, type=Path, help="best_model.pth from train_io.py")
    ap.add_argument("--sequence-dir", required=True, type=Path, help="Folder of ordered .jpg/.png frames")
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output preds.txt path (default: <sequence-dir>/preds.txt)",
    )
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--no-pretrained", action="store_true", help="Must match training (usually omit)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    img_paths = list_sequence_images(args.sequence_dir)
    if not img_paths:
        raise SystemExit(f"No .jpg/.png images in {args.sequence_dir}")

    try:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(args.checkpoint, map_location=device)
    model = build_resnet34_io(num_classes=2, pretrained=not args.no_pretrained).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    transform = build_eval_transform()

    raw_preds = run_inference(img_paths, model, device, transform, batch_size=args.batch_size)
    idxs = np.arange(len(img_paths), dtype=np.int64)
    out = np.stack((idxs, raw_preds), axis=-1)

    out_path = args.output if args.output is not None else Path(args.sequence_dir) / "preds.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(str(out_path), out.astype(np.int64), fmt="%d")
    print(f"Wrote {out_path} ({len(img_paths)} rows, columns: index pred)")


if __name__ == "__main__":
    main()
