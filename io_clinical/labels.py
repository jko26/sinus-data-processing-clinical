from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SequenceLabelSpec:
    """One video folder and which frame index ranges are inside (label=1)."""

    path: Path
    inside_chunks: list[tuple[int, int]]  # inclusive [start, end]


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    s = sorted(intervals, key=lambda x: (x[0], x[1]))
    out = [s[0]]
    for a, b in s[1:]:
        la, lb = out[-1]
        if a <= lb + 1:
            out[-1] = (la, max(lb, b))
        else:
            out.append((a, b))
    return out


def load_labels_yaml(path: str | Path) -> list[SequenceLabelSpec]:
    """
    YAML format:

    sequences:
      - path: /data/seq_a
        inside_chunks:
          - [0, 100]
          - [500, 720]
      - path: /data/seq_b
        inside_chunks:
          - [10, 200]
    """
    p = Path(path).expanduser().resolve()
    with open(p, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    if "sequences" not in raw:
        raise ValueError("YAML must contain top-level key 'sequences'")
    specs: list[SequenceLabelSpec] = []
    for i, item in enumerate(raw["sequences"]):
        if "path" not in item:
            raise ValueError(f"sequences[{i}] missing 'path'")
        chunks = item.get("inside_chunks") or item.get("chunks") or []
        parsed: list[tuple[int, int]] = []
        for c in chunks:
            if isinstance(c, (list, tuple)) and len(c) == 2:
                start, end = int(c[0]), int(c[1])
            else:
                raise ValueError(f"Invalid chunk {c!r} in sequences[{i}]")
            if start > end:
                raise ValueError(f"Chunk start > end: {start}, {end}")
            parsed.append((start, end))
        merged = _merge_intervals(parsed)
        specs.append(
            SequenceLabelSpec(path=Path(item["path"]).expanduser().resolve(), inside_chunks=merged)
        )
    if not specs:
        raise ValueError("No sequences defined in YAML")
    return specs


def labels_for_length(num_frames: int, inside_chunks: list[tuple[int, int]]) -> list[int]:
    """Per-frame binary labels: 1 = inside, 0 = outside. Chunks are inclusive indices."""
    y = [0] * num_frames
    for a, b in inside_chunks:
        a = max(0, a)
        b = min(num_frames - 1, b)
        if a > b:
            continue
        for i in range(a, b + 1):
            y[i] = 1
    return y
