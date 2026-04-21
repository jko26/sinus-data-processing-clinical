#!/usr/bin/env python3
"""
Generate two small synthetic JPEG sequences for smoke-testing training and inference.
Frames are solid colors: distinct RGB for "inside" vs "outside" regions so a quick training run can overfit.

Writes:
  <repo>/demo/synthetic/seq_a/frame_00000.jpg ...
  <repo>/demo/synthetic/seq_b/frame_00000.jpg ...

Run from anywhere; paths default to the sinus-data-processing-clinical repository root.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def write_sequence(
    out_dir: Path,
    num_frames: int,
    inside_ranges: list[tuple[int, int]],
    outside_rgb: tuple[int, int, int],
    inside_rgb: tuple[int, int, int],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    inside_set = set()
    for a, b in inside_ranges:
        for i in range(a, b + 1):
            if 0 <= i < num_frames:
                inside_set.add(i)

    for i in range(num_frames):
        color = inside_rgb if i in inside_set else outside_rgb
        img = Image.new("RGB", (512, 512), color=color)
        path = out_dir / f"frame_{i:05d}.jpg"
        img.save(path, quality=92)


def main() -> None:
    p = argparse.ArgumentParser(description="Create demo synthetic frame folders")
    p.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "demo/synthetic",
        help="Directory that will contain seq_a/ and seq_b/",
    )
    p.add_argument("--frames", type=int, default=100, help="Frames per sequence")
    args = p.parse_args()

    root = args.output_root.resolve()
    seq_a = root / "seq_a"
    seq_b = root / "seq_b"

    # Chunks must match demo/labels.demo.yaml
    write_sequence(
        seq_a,
        args.frames,
        inside_ranges=[(10, 35), (60, 85)],
        outside_rgb=(190, 45, 45),
        inside_rgb=(45, 170, 65),
    )
    write_sequence(
        seq_b,
        args.frames,
        inside_ranges=[(15, 45), (70, 90)],
        outside_rgb=(55, 55, 190),
        inside_rgb=(220, 200, 40),
    )

    print(f"Wrote {args.frames} frames each to:\n  {seq_a}\n  {seq_b}")
    print("Next: cd to the repo root and run training with demo/labels.demo.yaml")


if __name__ == "__main__":
    main()
