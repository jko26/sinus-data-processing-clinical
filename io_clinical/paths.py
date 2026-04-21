from __future__ import annotations

from pathlib import Path

from natsort import natsorted


def list_sequence_images(seq_dir: str | Path) -> list[Path]:
    """
    Ordered list of .jpg / .jpeg / .png images in seq_dir (non-recursive).
    Uses natural sort so frame2 comes before frame10 when names are not zero-padded.
    """
    d = Path(seq_dir).expanduser().resolve()
    if not d.is_dir():
        raise FileNotFoundError(f"Not a directory: {d}")
    exts = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
    paths: list[Path] = []
    for p in d.iterdir():
        if p.is_file() and p.suffix in exts:
            paths.append(p)
    return natsorted(paths)
