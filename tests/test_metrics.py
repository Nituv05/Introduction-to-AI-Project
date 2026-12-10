import numpy as np
import pytest

from fer import metrics

RNG = np.random.default_rng(0)
Y = RNG.integers(0, 8, 500)
P = np.where(RNG.random(500) < 0.7, Y, RNG.integers(0, 8, 500))


def test_confusion_matrix_counts():
    cm = metrics.confusion_matrix([0, 0, 1, 2], [0, 1, 1, 0], 3)
    np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 1, 0], [1, 0, 0]])


def test_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    assert metrics.accuracy(Y, P) == pytest.approx(sk.accuracy_score(Y, P))
    assert metrics.macro_f1(Y, P, 8) == pytest.approx(sk.f1_score(Y, P, average="macro"))
    np.testing.assert_allclose(metrics.per_class_f1(Y, P, 8), sk.f1_score(Y, P, average=None))
    np.testing.assert_array_equal(metrics.confusion_matrix(Y, P, 8), sk.confusion_matrix(Y, P))


def test_absent_class_has_zero_f1():
    f1 = metrics.per_class_f1([0, 1], [0, 1], 3)
    np.testing.assert_allclose(f1, [1, 1, 0])


def test_summarize_macro_f1_present():
    s = metrics.summarize(np.array([0, 1]), np.array([0, 1]), ["a", "b", "c"])
    assert s["macro_f1_present"] == pytest.approx(1.0)
    assert s["macro_f1"] == pytest.approx(2 / 3)


def test_mcnemar_identical_models():
    r = metrics.mcnemar(Y, P, P)
    assert r["p_value"] == 1.0 and r["a_only_correct"] == r["b_only_correct"] == 0


def test_mcnemar_clear_difference():
    better = Y.copy()
    r = metrics.mcnemar(Y, better, P)
    assert r["b_only_correct"] == 0
    assert r["a_only_correct"] == int(np.sum(P != Y))
    assert r["p_value"] < 1e-6


def test_mcnemar_exact_small_sample():
    # 2 vs 8 discordant pairs -> exact two-sided binomial p = 0.109375
    y = np.zeros(10, dtype=int)
    a = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    b = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert metrics.mcnemar(y, a, b)["p_value"] == pytest.approx(0.109375)


def test_paired_bootstrap():
    same = metrics.paired_bootstrap(Y, P, P, n_boot=200)
    assert same["delta"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    diff = metrics.paired_bootstrap(Y, Y, P, n_boot=500)
    assert diff["delta"] == pytest.approx(1 - metrics.accuracy(Y, P))
    assert diff["ci_low"] > 0 and diff["p_value"] < 0.01


def test_human_confusion_rows():
    votes = np.array([[8, 2, 0], [6, 4, 0], [0, 0, 10]], dtype=float)
    labels = np.array([0, 0, 2])
    h = metrics.human_confusion(votes, labels, 3)
    np.testing.assert_allclose(h[0], [0.7, 0.3, 0.0])
    np.testing.assert_allclose(h[1], [0, 0, 0])  # no image labelled 1
    np.testing.assert_allclose(h[2], [0, 0, 1])


def test_confusion_similarity():
    cm = RNG.random((8, 8))
    assert metrics.confusion_similarity(cm, cm)["spearman_rho"] == pytest.approx(1.0)
    assert metrics.confusion_similarity(cm, cm)["n_pairs"] == 56


def test_accuracy_by_agreement():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    agree = np.array([0.55, 0.55, 0.95, 0.95])
    rows = metrics.accuracy_by_agreement(y, p, agree, bins=(0.5, 0.9, 1.0001))
    assert [r["n"] for r in rows] == [2, 2]
    assert [r["accuracy"] for r in rows] == [0.5, 1.0]
