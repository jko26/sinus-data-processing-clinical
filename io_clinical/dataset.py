from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from io_clinical.preprocess import build_eval_transform, preprocess_frame


class FramePathDataset(Dataset):
    """Pairs of image path and integer label (0 = outside, 1 = inside)."""

    def __init__(self, paths: list[Path], labels: list[int]):
        if len(paths) != len(labels):
            raise ValueError("paths and labels length mismatch")
        self.paths = paths
        self.labels = labels
        self._transform = build_eval_transform()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        p = self.paths[idx]
        y = self.labels[idx]
        x = preprocess_frame(p, self._transform)
        return x, torch.tensor(y, dtype=torch.long)


def build_frame_lists_from_specs(
    specs: list,
    subsample: int = 1,
) -> tuple[list[Path], list[int], list[str]]:
    """
    Flatten labeled sequences into (paths, labels, sequence_ids for grouping).
    subsample: keep every k-th frame (1 = all frames).
    """
    from io_clinical.labels import labels_for_length
    from io_clinical.paths import list_sequence_images

    all_paths: list[Path] = []
    all_labels: list[int] = []
    seq_ids: list[str] = []

    for spec in specs:
        imgs = list_sequence_images(spec.path)
        n = len(imgs)
        if n == 0:
            raise ValueError(f"No images in {spec.path}")
        per = labels_for_length(n, spec.inside_chunks)
        sid = spec.path.name
        for i in range(0, n, subsample):
            all_paths.append(imgs[i])
            all_labels.append(per[i])
            seq_ids.append(sid)
    return all_paths, all_labels, seq_ids
