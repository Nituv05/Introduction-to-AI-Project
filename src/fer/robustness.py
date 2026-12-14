"""Webcam-like capture conditions applied to 48x48 FER faces (RQ5).

Each condition maps a 48x48 grayscale PIL image to another one, before the
model's own transform. They stand in for what changes between FERPlus and a
live webcam: lighting, focus, sensor noise, distance (resolution), head tilt
and partial occlusion. Noise is seeded per image so results are repeatable.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

FER_SIZE = 48
# Rows of the roughly aligned 48x48 crop covered by the occlusion conditions.
EYE_ROWS = (12, 25)
MOUTH_ROWS = (31, 48)


def _occlude(img: Image.Image, rows: tuple[int, int]) -> Image.Image:
    arr = np.asarray(img, dtype=np.uint8).copy()
    arr[rows[0]:rows[1]] = int(arr.mean())
    return Image.fromarray(arr)


def _noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    arr = arr + np.random.default_rng(seed).normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _low_res(img: Image.Image, size: int) -> Image.Image:
    small = img.resize((size, size), Image.Resampling.BILINEAR)
    return small.resize((FER_SIZE, FER_SIZE), Image.Resampling.BILINEAR)


def _rotate(img: Image.Image, degrees: float) -> Image.Image:
    fill = int(np.asarray(img).mean())
    return img.rotate(degrees, resample=Image.Resampling.BILINEAR, fillcolor=fill)


# name -> (description, function(img, seed) -> img). Order is the order of tables and figures.
CONDITIONS: dict[str, tuple[str, Callable[[Image.Image, int], Image.Image]]] = {
    "clean": ("Original FERPlus test image", lambda im, s: im),
    "dark": ("Dim light: brightness x0.4", lambda im, s: ImageEnhance.Brightness(im).enhance(0.4)),
    "bright": ("Over-exposed: brightness x1.8", lambda im, s: ImageEnhance.Brightness(im).enhance(1.8)),
    "low_contrast": ("Flat light: contrast x0.4", lambda im, s: ImageEnhance.Contrast(im).enhance(0.4)),
    "blur": ("Out of focus: Gaussian blur, radius 1.2 px", lambda im, s: im.filter(ImageFilter.GaussianBlur(1.2))),
    "noise": ("Sensor noise: Gaussian, sigma 20", lambda im, s: _noise(im, 20.0, s)),
    "low_res": ("Far from camera: 16x16 then upscaled", lambda im, s: _low_res(im, 16)),
    "tilt": ("Head tilt: rotated 25 degrees", lambda im, s: _rotate(im, 25.0)),
    "cover_eyes": ("Eye band covered", lambda im, s: _occlude(im, EYE_ROWS)),
    "cover_mouth": ("Lower face (mouth) covered", lambda im, s: _occlude(im, MOUTH_ROWS)),
}


def apply(condition: str, images: list[Image.Image]) -> list[Image.Image]:
    """Apply one named condition to every image; image i always gets noise seed i."""
    fn = CONDITIONS[condition][1]
    return [fn(img.convert("L"), i) for i, img in enumerate(images)]
