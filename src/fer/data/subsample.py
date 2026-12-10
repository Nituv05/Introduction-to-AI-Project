"""Stratified, nested training subsets for the data-efficiency study (RQ2)."""

from __future__ import annotations

import math

import numpy as np


def stratified_subsample(
    labels: np.ndarray,
    fraction: float,
    seed: int,
    min_per_class: int = 1,
) -> np.ndarray:
    """Pick ``fraction`` of the samples of every class.

    Returns sorted positions into ``labels``. Each class is shuffled with a
    permutation that depends only on ``seed``, and the first
    ``ceil(fraction * n_class)`` items are kept. Two consequences:

    * class proportions match the full set (rare classes such as contempt
      keep at least ``min_per_class`` examples), and
    * subsets are **nested** for a fixed seed (1% is inside 5% is inside 10%),
      so differences between fractions are not confounded by which images
      happened to be drawn.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    labels = np.asarray(labels)
    if fraction == 1:
        return np.arange(len(labels))

    rng = np.random.default_rng(seed)
    chosen = []
    for cls in np.unique(labels):
        members = np.flatnonzero(labels == cls)
        members = members[rng.permutation(len(members))]
        # round() first: 0.1 * 300 is 30.000000000000004 in floating point, which ceil would turn into 31.
        n_keep = min(len(members), max(min_per_class, math.ceil(round(fraction * len(members), 9))))
        chosen.append(members[:n_keep])
    return np.sort(np.concatenate(chosen))
