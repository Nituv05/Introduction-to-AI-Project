"""External test sets stored as ``root/<emotion>/<image>`` folders (RQ5).

Used for RAF-DB, JAFFE and the team's webcam set. Images are expected to be
face crops already (see scripts/prepare_external.py and the demo's capture
mode) and are converted with the same ``face_crop_to_fer`` as the demo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from fer.data.transforms import face_crop_to_fer

# Folder name (lower-case) -> FERPlus class index.
ALIASES = {
    "neutral": 0,
    "happiness": 1, "happy": 1,
    "surprise": 2, "surprised": 2,
    "sadness": 3, "sad": 3,
    "anger": 4, "angry": 4,
    "disgust": 5, "disgusted": 5,
    "fear": 6, "fearful": 6, "afraid": 6,
    "contempt": 7,
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_image_folder(root: str | Path) -> tuple[list[Image.Image], np.ndarray, list[str]]:
    """Return FER-style 48x48 grayscale images, labels and file paths."""
    images, labels, paths = [], [], []
    root = Path(root)
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        key = class_dir.name.lower()
        if key not in ALIASES:
            raise ValueError(f"folder {class_dir} is not an emotion name; expected one of {sorted(ALIASES)}")
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            arr = np.asarray(Image.open(path).convert("RGB"))
            images.append(face_crop_to_fer(arr, bgr=False))
            labels.append(ALIASES[key])
            paths.append(str(path))
    if not images:
        raise ValueError(f"no images found under {root}")
    return images, np.asarray(labels, dtype=np.int64), paths
