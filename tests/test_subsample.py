import numpy as np
import pytest

from fer.data.subsample import stratified_subsample

LABELS = np.repeat(np.arange(8), [400, 300, 200, 150, 100, 50, 30, 3])


def test_full_fraction_returns_everything():
    np.testing.assert_array_equal(stratified_subsample(LABELS, 1.0, seed=0), np.arange(len(LABELS)))


def test_class_proportions_are_kept():
    idx = stratified_subsample(LABELS, 0.1, seed=0)
    counts = np.bincount(LABELS[idx], minlength=8)
    np.testing.assert_array_equal(counts, [40, 30, 20, 15, 10, 5, 3, 1])


def test_rare_class_keeps_min_per_class():
    idx = stratified_subsample(LABELS, 0.01, seed=0, min_per_class=2)
    assert np.bincount(LABELS[idx], minlength=8)[7] == 2


def test_reproducible_and_seed_dependent():
    a = stratified_subsample(LABELS, 0.25, seed=3)
    np.testing.assert_array_equal(a, stratified_subsample(LABELS, 0.25, seed=3))
    assert not np.array_equal(a, stratified_subsample(LABELS, 0.25, seed=4))


def test_subsets_are_nested():
    fractions = [0.01, 0.05, 0.1, 0.25, 0.5]
    subsets = [set(stratified_subsample(LABELS, f, seed=1).tolist()) for f in fractions]
    for small, large in zip(subsets, subsets[1:]):
        assert small <= large


def test_sorted_unique_indices():
    idx = stratified_subsample(LABELS, 0.3, seed=0)
    assert np.all(np.diff(idx) > 0)


@pytest.mark.parametrize("fraction", [0, -0.1, 1.5])
def test_invalid_fraction(fraction):
    with pytest.raises(ValueError):
        stratified_subsample(LABELS, fraction, seed=0)
