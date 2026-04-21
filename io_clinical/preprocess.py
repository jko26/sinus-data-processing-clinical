from __future__ import annotations

from pathlib import Path

from PIL import Image
from torchvision import transforms


def build_eval_transform() -> transforms.Compose:
    """
    Match sinus-data-processing curate_sequence.py:
    downsample x2, center crop 224, ToTensor, Normalize to [-1, 1] per channel.
    """
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def preprocess_frame(
    img_path: str | Path,
    transform: transforms.Compose,
    downsample_factor: int = 2,
    crop_size: tuple[int, int] = (224, 224),
):
    """Load RGB, downsample, center crop, then tensor + normalize."""
    image = Image.open(img_path).convert("RGB")
    w, h = image.size
    image = image.resize((w // downsample_factor, h // downsample_factor))
    image = transforms.CenterCrop(crop_size)(image)
    return transform(image)
