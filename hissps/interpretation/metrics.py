from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def accuracy(predictions: NDArray[np.int64], labels: NDArray[np.int64]) -> float:
    if labels.size == 0:
        return 0.0
    return float((predictions == labels).mean())


def _binary_auc(scores: NDArray[np.float64], positive: NDArray[np.bool_]) -> float:
    order = np.argsort(-scores, kind="stable")
    ranked = positive[order]
    total_pos = int(ranked.sum())
    total_neg = int((~ranked).sum())
    if total_pos == 0 or total_neg == 0:
        return 0.5
    tpr = np.concatenate([[0.0], np.cumsum(ranked) / total_pos])
    fpr = np.concatenate([[0.0], np.cumsum(~ranked) / total_neg])
    return float(np.trapezoid(tpr, fpr))


def macro_auc(
    probabilities: NDArray[np.float64], labels: NDArray[np.int64], num_classes: int
) -> float:
    values = []
    for klass in range(num_classes):
        positive = labels == klass
        if positive.any() and (~positive).any():
            values.append(_binary_auc(probabilities[:, klass], positive))
    if not values:
        return 0.5
    return float(np.mean(values))


def _confusion(
    predictions: NDArray[np.int64], labels: NDArray[np.int64], num_classes: int
) -> NDArray[np.int64]:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, guess in zip(labels.tolist(), predictions.tolist(), strict=False):
        matrix[truth, guess] += 1
    return matrix


def macro_f1(predictions: NDArray[np.int64], labels: NDArray[np.int64], num_classes: int) -> float:
    matrix = _confusion(predictions, labels, num_classes)
    scores = []
    for klass in range(num_classes):
        true_pos = matrix[klass, klass]
        predicted = matrix[:, klass].sum()
        actual = matrix[klass, :].sum()
        if predicted == 0 or actual == 0:
            scores.append(0.0)
            continue
        precision = true_pos / predicted
        recall = true_pos / actual
        if precision + recall == 0:
            scores.append(0.0)
        else:
            scores.append(2 * precision * recall / (precision + recall))
    return float(np.mean(scores))


def sensitivity(
    predictions: NDArray[np.int64], labels: NDArray[np.int64], num_classes: int
) -> float:
    matrix = _confusion(predictions, labels, num_classes)
    recalls = []
    for klass in range(num_classes):
        actual = matrix[klass, :].sum()
        if actual > 0:
            recalls.append(matrix[klass, klass] / actual)
    if not recalls:
        return 0.0
    return float(np.mean(recalls))


def specificity(
    predictions: NDArray[np.int64], labels: NDArray[np.int64], num_classes: int
) -> float:
    matrix = _confusion(predictions, labels, num_classes)
    total = matrix.sum()
    scores = []
    for klass in range(num_classes):
        true_pos = matrix[klass, klass]
        actual = matrix[klass, :].sum()
        predicted = matrix[:, klass].sum()
        true_neg = total - actual - predicted + true_pos
        negatives = total - actual
        if negatives > 0:
            scores.append(true_neg / negatives)
    if not scores:
        return 0.0
    return float(np.mean(scores))
