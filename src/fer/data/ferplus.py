"""Load FER2013 images with FERPlus labels.

FER2013 (``fer2013.csv``) holds 35,887 grayscale 48x48 faces. FERPlus
(``fer2013new.csv``, Microsoft) re-labels the *same rows in the same order*
with the votes of 10 crowd annotators over 8 emotions plus ``unknown`` and
``NF`` (not a face). We keep the vote counts because they are the
"human confusion" signal used in RQ3.

This module is torch-free so it can be unit-tested and used in analysis
notebooks without a GPU stack.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fer import CLASSES, NUM_CLASSES

VOTE_COLUMNS = CLASSES + ["unknown", "NF"]
SPLIT_NAMES = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}
IMG_SIZE = 48


@dataclass
class FERPlusData:
    """All usable FERPlus images (rows dropped by the label policy are removed).

    Attributes:
        images: (N, 48, 48) uint8 grayscale faces.
        labels: (N,) int64 class index into ``fer.CLASSES``.
        votes: (N, 8) float32 raw annotator vote counts for the 8 emotions.
        split: (N,) str, one of ``train`` / ``val`` / ``test``.
        source_index: (N,) int64 row index in the original fer2013.csv, so
            predictions can always be traced back to the original image.
    """

    images: np.ndarray
    labels: np.ndarray
    votes: np.ndarray
    split: np.ndarray
    source_index: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)

    def indices(self, split: str) -> np.ndarray:
        """Positions (into this object's arrays) of all images in ``split``."""
        return np.flatnonzero(self.split == split)

    def vote_distribution(self) -> np.ndarray:
        """Annotator votes normalised to a probability distribution per image."""
        totals = self.votes.sum(axis=1, keepdims=True)
        return self.votes / np.maximum(totals, 1e-12)

    def agreement(self) -> np.ndarray:
        """Fraction of (emotion) votes that went to the most voted emotion."""
        return self.vote_distribution().max(axis=1)


def ferplus_label(votes: np.ndarray, policy: str = "majority") -> int:
    """Turn one row of 10 vote counts into a class index, or -1 to drop it.

    Follows the official FERPlus "majority" rule: votes of 1 are treated as
    outliers and removed, then the top emotion must hold strictly more than
    half of the remaining votes. Images whose winner is ``unknown`` or ``NF``
    are dropped.

    ``policy="plurality"`` keeps any image with a unique top emotion, which
    keeps more (and harder) images; useful as an ablation.
    """
    votes = np.asarray(votes, dtype=np.float64).copy()
    if votes.shape != (len(VOTE_COLUMNS),):
        raise ValueError(f"expected {len(VOTE_COLUMNS)} vote counts, got shape {votes.shape}")
    votes[votes <= 1] = 0.0  # single-vote outlier removal (FERPlus convention)
    total = votes.sum()
    if total <= 0:
        return -1

    top = votes.max()
    winners = np.flatnonzero(votes == top)
    if len(winners) != 1:
        return -1
    winner = int(winners[0])
    if winner >= NUM_CLASSES:  # unknown or not-a-face
        return -1

    if policy == "majority":
        return winner if top > 0.5 * total else -1
    if policy == "plurality":
        return winner
    raise ValueError(f"unknown label policy: {policy!r}")


def _parse_pixels(pixel_strings: pd.Series) -> np.ndarray:
    images = np.stack([np.asarray(s.split(), dtype=np.uint8) for s in pixel_strings])
    if images.shape[1] != IMG_SIZE * IMG_SIZE:
        raise ValueError(f"expected {IMG_SIZE * IMG_SIZE} pixels per image, got {images.shape[1]}")
    return images.reshape(-1, IMG_SIZE, IMG_SIZE)


def load_ferplus(
    fer2013_csv: str | Path,
    ferplus_csv: str | Path,
    policy: str = "majority",
    cache_path: str | Path | None = None,
) -> FERPlusData:
    """Join fer2013.csv pixels with fer2013new.csv votes and apply the label policy.

    Rows FERPlus removed (empty ``Image name``) and rows the policy rejects are
    dropped. If ``cache_path`` is given the parsed result is stored as .npz,
    which turns a ~20 s CSV parse into well under a second on later runs.
    """
    if cache_path is not None and Path(cache_path).exists():
        cached = np.load(cache_path, allow_pickle=False)
        if str(cached["policy"]) == policy:
            return FERPlusData(
                images=cached["images"],
                labels=cached["labels"],
                votes=cached["votes"],
                split=cached["split"],
                source_index=cached["source_index"],
            )

    fer = pd.read_csv(fer2013_csv)
    plus = pd.read_csv(ferplus_csv)
    if len(fer) != len(plus):
        raise ValueError(
            f"{fer2013_csv} has {len(fer)} rows but {ferplus_csv} has {len(plus)}; "
            "FERPlus labels only line up with the original, unshuffled fer2013.csv"
        )
    if not (fer["Usage"].values == plus["Usage"].values).all():
        raise ValueError("Usage columns of fer2013.csv and fer2013new.csv disagree; files are misaligned")

    raw_votes = plus[VOTE_COLUMNS].to_numpy(dtype=np.float64)
    labels = np.array([ferplus_label(v, policy) for v in raw_votes], dtype=np.int64)
    has_image = plus["Image name"].notna() & (plus["Image name"].astype(str).str.strip() != "")
    keep = np.flatnonzero(has_image.to_numpy() & (labels >= 0))

    data = FERPlusData(
        images=_parse_pixels(fer["pixels"].iloc[keep]),
        labels=labels[keep],
        votes=raw_votes[keep, :NUM_CLASSES].astype(np.float32),
        split=plus["Usage"].map(SPLIT_NAMES).to_numpy()[keep].astype(str),
        source_index=keep.astype(np.int64),
    )

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            images=data.images,
            labels=data.labels,
            votes=data.votes,
            split=data.split,
            source_index=data.source_index,
            policy=np.array(policy),
        )
    return data
