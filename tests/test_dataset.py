import numpy as np
import pandas as pd
import pytest

from fer.data.ferplus import ferplus_label, load_ferplus


def votes(*counts):
    """Build a 10-entry vote row from leading counts."""
    row = list(counts) + [0] * (10 - len(counts))
    return np.array(row, dtype=float)


class TestFerplusLabel:
    def test_clear_majority(self):
        assert ferplus_label(votes(0, 7, 3)) == 1

    def test_single_votes_are_outliers(self):
        # 5 happiness vs four single votes: after outlier removal 5/5 > 50%.
        assert ferplus_label(votes(1, 5, 1, 1, 1)) == 1

    def test_no_strict_majority_is_dropped(self):
        assert ferplus_label(votes(5, 5)) == -1
        assert ferplus_label(votes(4, 3, 3)) == -1

    def test_plurality_keeps_unique_winner(self):
        assert ferplus_label(votes(4, 3, 3), policy="plurality") == 0
        assert ferplus_label(votes(4, 4, 2), policy="plurality") == -1

    def test_unknown_and_not_face_are_dropped(self):
        assert ferplus_label(votes(0, 0, 0, 0, 0, 0, 0, 0, 8, 2)) == -1
        assert ferplus_label(votes(0, 0, 0, 0, 0, 0, 0, 0, 2, 8)) == -1

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError):
            ferplus_label(np.zeros(8))

    def test_unknown_policy_raises(self):
        with pytest.raises(ValueError):
            ferplus_label(votes(9, 1), policy="soft")


def test_load_ferplus(fer_csvs):
    fer_path, plus_path, expected = fer_csvs
    data = load_ferplus(fer_path, plus_path)
    assert len(data) == len(expected) == 93
    np.testing.assert_array_equal(data.labels, expected)
    assert data.images.shape == (93, 48, 48) and data.images.dtype == np.uint8
    assert data.votes.shape == (93, 8)
    np.testing.assert_allclose(data.vote_distribution().sum(axis=1), 1.0)
    assert set(data.split) == {"train", "val", "test"}
    assert len(data.indices("train")) == 61  # 64 training rows minus the 3 dropped ones
    assert not {5, 6, 7} & set(data.source_index.tolist())


def test_images_match_source_rows(fer_csvs):
    fer_path, plus_path, _ = fer_csvs
    data = load_ferplus(fer_path, plus_path)
    raw = pd.read_csv(fer_path)
    for pos in (0, 10, len(data) - 1):
        row = raw.pixels.iloc[data.source_index[pos]]
        np.testing.assert_array_equal(data.images[pos].ravel(), np.array(row.split(), dtype=np.uint8))


def test_cache_roundtrip(fer_csvs, tmp_path):
    fer_path, plus_path, _ = fer_csvs
    cache = tmp_path / "cache.npz"
    first = load_ferplus(fer_path, plus_path, cache_path=cache)
    assert cache.exists()
    second = load_ferplus(fer_path, plus_path, cache_path=cache)
    np.testing.assert_array_equal(first.images, second.images)
    np.testing.assert_array_equal(first.split, second.split)


def test_misaligned_files_raise(fer_csvs, tmp_path):
    fer_path, plus_path, _ = fer_csvs
    short = tmp_path / "short.csv"
    pd.read_csv(plus_path).iloc[:-1].to_csv(short, index=False)
    with pytest.raises(ValueError, match="rows"):
        load_ferplus(fer_path, short)
