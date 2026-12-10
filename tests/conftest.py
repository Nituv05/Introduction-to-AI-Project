"""Shared fixtures: a tiny synthetic FER2013 + FERPlus pair with known labels."""

import numpy as np
import pandas as pd
import pytest

from fer.data.ferplus import VOTE_COLUMNS

SPLITS = ["Training", "PublicTest", "PrivateTest"]


def make_votes(label: int) -> list[int]:
    """10 votes with a clear majority for ``label`` (8 votes) plus one stray vote."""
    votes = [0] * len(VOTE_COLUMNS)
    votes[label] = 8
    votes[(label + 1) % 8] = 2
    return votes


@pytest.fixture
def fer_csvs(tmp_path):
    """Write fer2013.csv / fer2013new.csv; returns (paths, expected labels per kept row)."""
    rng = np.random.default_rng(0)
    fer_rows, plus_rows, expected = [], [], []
    for i in range(96):
        usage = SPLITS[0] if i < 64 else SPLITS[1] if i < 80 else SPLITS[2]
        label = i % 8
        pixels = " ".join(map(str, rng.integers(0, 256, 48 * 48)))
        fer_rows.append({"emotion": 0, "pixels": pixels, "Usage": usage})
        name = f"fer{i:07d}.png"
        votes = make_votes(label)
        if i == 5:      # removed by FERPlus: no image name
            name = ""
        elif i == 6:    # majority is "unknown"
            votes = [0] * 8 + [9, 1]
        elif i == 7:    # no majority: 4/4/2 split
            votes = [4, 4, 2, 0, 0, 0, 0, 0, 0, 0]
        else:
            expected.append(label)
        plus_rows.append({"Usage": usage, "Image name": name, **dict(zip(VOTE_COLUMNS, votes))})
    fer_path, plus_path = tmp_path / "fer2013.csv", tmp_path / "fer2013new.csv"
    pd.DataFrame(fer_rows).to_csv(fer_path, index=False)
    pd.DataFrame(plus_rows).to_csv(plus_path, index=False)
    return fer_path, plus_path, np.array(expected)
