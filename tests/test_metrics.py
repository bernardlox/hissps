from __future__ import annotations

import numpy as np

from hissps.interpretation import metrics


def test_accuracy_reference() -> None:
    predictions = np.array([0, 1, 2, 3], dtype=np.int64)
    labels = np.array([0, 1, 2, 2], dtype=np.int64)
    assert metrics.accuracy(predictions, labels) == 0.75


def test_macro_f1_perfect() -> None:
    predictions = np.array([0, 1, 2, 3], dtype=np.int64)
    labels = np.array([0, 1, 2, 3], dtype=np.int64)
    assert metrics.macro_f1(predictions, labels, 4) == 1.0


def test_macro_auc_separable() -> None:
    probabilities = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]], dtype=np.float64)
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    assert metrics.macro_auc(probabilities, labels, 2) == 1.0


def test_sensitivity_specificity_bounds() -> None:
    predictions = np.array([0, 1, 1, 0], dtype=np.int64)
    labels = np.array([0, 1, 0, 0], dtype=np.int64)
    sens = metrics.sensitivity(predictions, labels, 2)
    spec = metrics.specificity(predictions, labels, 2)
    assert 0.0 <= sens <= 1.0
    assert 0.0 <= spec <= 1.0
