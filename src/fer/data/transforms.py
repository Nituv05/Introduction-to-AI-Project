"""Preprocessing shared by training, evaluation and the webcam demo.

The demo must feed the model images that look like FER2013 (tight grayscale
48x48 crops); otherwise accuracy drops sharply. So every face, from the CSV or
from a webcam, goes through ``face_crop_to_fer`` (webcam only) and then the
same ``build_transforms(..., train=False)``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image

FER_SIZE = 48


def build_transforms(
    img_size: int,
    in_chans: int,
    mean: Sequence[float],
    std: Sequence[float],
    train: bool,
):
    """torchvision pipeline from a 48x48 grayscale PIL image to a normalised tensor.

    Training augmentation is deliberately standard (scale-crop, flip, small
    rotation) and identical for every model, so RQ1 compares architectures
    rather than augmentation recipes.
    """
    from torchvision import transforms as T

    steps = [T.Resize(img_size, interpolation=T.InterpolationMode.BICUBIC)]
    if train:
        steps += [
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
        ]
    steps += [
        T.Grayscale(num_output_channels=in_chans),  # 1 channel for scratch CNN, 3 for pretrained
        T.ToTensor(),
        T.Normalize(mean=list(mean)[:in_chans], std=list(std)[:in_chans]),
    ]
    return T.Compose(steps)


def expand_box(
    x: int, y: int, w: int, h: int, margin: float, frame_w: int, frame_h: int
) -> tuple[int, int, int, int]:
    """Grow a face box by ``margin`` on every side, make it square, clip to the frame.

    FER2013 crops are square and fairly tight; a small margin (~0.1) around a
    detector box gives a similar framing.
    """
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + 2 * margin)
    x0 = int(round(max(0, cx - side / 2)))
    y0 = int(round(max(0, cy - side / 2)))
    x1 = int(round(min(frame_w, cx + side / 2)))
    y1 = int(round(min(frame_h, cy + side / 2)))
    return x0, y0, x1 - x0, y1 - y0


def face_crop_to_fer(crop: np.ndarray, bgr: bool = True) -> Image.Image:
    """Convert a colour (or gray) face crop to a FER2013-like 48x48 grayscale image.

    ``bgr=True`` for OpenCV frames, which store channels as BGR.
    """
    if crop.ndim == 3:
        if bgr:
            crop = crop[..., ::-1]
        img = Image.fromarray(np.ascontiguousarray(crop)).convert("L")
    else:
        img = Image.fromarray(crop)
    return img.resize((FER_SIZE, FER_SIZE), Image.Resampling.BILINEAR)
