#!/usr/bin/env python3
"""
Train inside/outside classifier from chunk labels (YAML).
Sequence-level train/val split; checkpoint compatible with infer_io.py / curate-style keys.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from io_clinical.dataset import FramePathDataset, build_frame_lists_from_specs
from io_clinical.labels import load_labels_yaml
from io_clinical.model import build_resnet34_io


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sequence_level_split(unique_seqs: list[str], val_fraction: float, seed: int) -> tuple[set[str], set[str]]:
    """Hold out whole sequences for validation (requires >= 2 sequences)."""
    rng = random.Random(seed)
    u = list(unique_seqs)
    rng.shuffle(u)
    n_val = max(1, int(round(len(u) * val_fraction)))
    if len(u) >= 2 and n_val >= len(u):
        n_val = len(u) - 1
    val_set = set(u[:n_val])
    train_set = set(u[n_val:])
    return train_set, val_set


def main() -> None:
    p = argparse.ArgumentParser(description="Train IO ResNet34 from chunk-labeled YAML")
    p.add_argument("--labels", required=True, type=Path, help="YAML with sequences and inside_chunks")
    p.add_argument("--output-dir", type=Path, default=Path("runs/io_train"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--subsample", type=int, default=1, help="Use every k-th frame (1 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-pretrained", action="store_true", help="Random init instead of ImageNet")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    specs = load_labels_yaml(args.labels)
    paths, labels, seq_ids = build_frame_lists_from_specs(specs, subsample=args.subsample)
    n = len(paths)
    print(f"Total labeled frames: {n}")

    unique_seqs = sorted(set(seq_ids))

    if len(unique_seqs) == 1:
        print(
            "Warning: only one sequence in YAML — using random 80/20 frame split "
            "(add more sequences for sequence-level validation)."
        )
        train_seqs = val_seqs = unique_seqs
        idxs = list(range(n))
        random.Random(args.seed).shuffle(idxs)
        n_val = max(1, int(0.2 * n))
        val_idx_set = set(idxs[:n_val])
        train_indices = [i for i in range(n) if i not in val_idx_set]
        val_indices = [i for i in range(n) if i in val_idx_set]
    else:
        train_seqs, val_seqs = sequence_level_split(unique_seqs, args.val_fraction, args.seed)
        train_indices = [i for i in range(n) if seq_ids[i] in train_seqs]
        val_indices = [i for i in range(n) if seq_ids[i] in val_seqs]

    print(f"Sequences train={sorted(train_seqs)} val={sorted(val_seqs)}")
    print(f"Frames train={len(train_indices)} val={len(val_indices)}")

    full_ds = FramePathDataset(paths, labels)
    train_ds = Subset(full_ds, train_indices)
    val_ds = Subset(full_ds, val_indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    # class weights (inverse frequency on training set)
    train_labels = [labels[i] for i in train_indices]
    counts = defaultdict(int)
    for lb in train_labels:
        counts[lb] += 1
    n0 = counts.get(0, 1)
    n1 = counts.get(1, 1)
    nt = len(train_labels)
    w0 = nt / (2 * n0)
    w1 = nt / (2 * n1)
    crit = nn.CrossEntropyLoss(
        weight=torch.tensor([w0, w1], device=device, dtype=torch.float32)
    )

    model = build_resnet34_io(num_classes=2, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val = -1.0
    best_path = args.output_dir / "best_model.pth"

    meta = {
        "labels_yaml": str(args.labels.resolve()),
        "val_fraction": args.val_fraction,
        "subsample": args.subsample,
        "seed": args.seed,
        "train_sequences": sorted(train_seqs),
        "val_sequences": sorted(val_seqs),
        "pretrained": not args.no_pretrained,
    }
    with open(args.output_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for xb, yb in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs} train"):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * xb.size(0)
        train_loss = loss_sum / len(train_indices)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                pred = model(xb).argmax(dim=1)
                correct += (pred == yb).sum().item()
                total += yb.numel()
        val_acc = correct / max(1, total)
        print(f"epoch {epoch}: train_loss={train_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc >= best_val:
            best_val = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "meta": meta,
                },
                best_path,
            )
            print(f"  saved {best_path}")

    print(f"Done. Best val_acc={best_val:.4f} -> {best_path}")


if __name__ == "__main__":
    main()
