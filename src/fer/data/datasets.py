"""PyTorch Dataset over a FERPlusData object."""

from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from fer.data.ferplus import FERPlusData


class FERPlusDataset(Dataset):
    """Yields ``(image_tensor, label, position)``.

    ``position`` indexes into the FERPlusData arrays, so saved predictions
    can be joined back to votes / source_index for the analyses.
    """

    def __init__(self, data: FERPlusData, positions: np.ndarray, transform: Callable):
        self.data = data
        self.positions = np.asarray(positions)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, i: int):
        pos = int(self.positions[i])
        img = Image.fromarray(self.data.images[pos])  # 2-D uint8 -> mode "L"
        return self.transform(img), int(self.data.labels[pos]), pos
