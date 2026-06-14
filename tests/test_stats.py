from __future__ import annotations

from hissps.interpretation.inference_stats import benjamini_hochberg, bootstrap_ci, paired_t_test


def test_benjamini_hochberg_rejects_small() -> None:
    rejected = benjamini_hochberg([0.001, 0.5, 0.02, 0.8], alpha=0.05)
    assert rejected == [True, False, True, False]


def test_paired_t_detects_difference() -> None:
    _, p_value = paired_t_test([2.0, 4.0, 6.0, 8.0], [1.0, 2.0, 3.0, 4.0])
    assert 0.0 <= p_value <= 0.1


def test_paired_t_identical_is_one() -> None:
    _, p_value = paired_t_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert p_value == 1.0


def test_bootstrap_ci_orders_bounds() -> None:
    low, high = bootstrap_ci([0.1, 0.2, 0.3, 0.4, 0.5], iterations=200, seed=1)
    assert low <= high


def test_bootstrap_ci_constant() -> None:
    low, high = bootstrap_ci([0.5, 0.5, 0.5], iterations=50, seed=2)
    assert low == 0.5 and high == 0.5
