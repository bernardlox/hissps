from __future__ import annotations

import math

import numpy as np


def benjamini_hochberg(pvalues: list[float], alpha: float = 0.05) -> list[bool]:
    count = len(pvalues)
    if count == 0:
        return []
    order = sorted(range(count), key=lambda i: pvalues[i])
    rejected = [False] * count
    threshold_rank = -1
    for rank, index in enumerate(order, start=1):
        if pvalues[index] <= alpha * rank / count:
            threshold_rank = rank
    for rank, index in enumerate(order, start=1):
        if rank <= threshold_rank:
            rejected[index] = True
    return rejected


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def paired_t_test(first: list[float], second: list[float]) -> tuple[float, float]:
    diff = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    n = diff.size
    if n < 2:
        return 0.0, 1.0
    mean = float(diff.mean())
    std = float(diff.std(ddof=1))
    if std == 0.0:
        return 0.0, 1.0
    t_stat = mean / (std / math.sqrt(n))
    dof = n - 1
    p_value = _betai(dof / 2.0, 0.5, dof / (dof + t_stat * t_stat))
    return t_stat, p_value


def bootstrap_ci(
    values: list[float], iterations: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    sample = np.asarray(values, dtype=np.float64)
    if sample.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for i in range(iterations):
        draw = rng.choice(sample, size=sample.size, replace=True)
        means[i] = draw.mean()
    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return low, high
