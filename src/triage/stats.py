"""Percentile comparison of frame times and bootstrap intervals."""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

MIN_CHANGE = {50: 0.03, 95: 0.05, 99: 0.10}


class Interval(NamedTuple):
    """A point estimate with a 95 percent bootstrap interval."""

    estimate: float
    low: float
    high: float


def compare_samples(
    baseline: Sequence[float], candidate: Sequence[float], resamples: int = 400, seed: int = 0
) -> dict[int, Interval]:
    """Return the relative change of the median, 95th and 99th percentile."""
    rng, levels = np.random.default_rng(seed), list(MIN_CHANGE)
    before, after = np.asarray(baseline, dtype=float), np.asarray(candidate, dtype=float)
    estimate = np.percentile(after, levels) / np.percentile(before, levels) - 1
    draws_before = before[rng.integers(0, before.size, (resamples, before.size))]
    draws_after = after[rng.integers(0, after.size, (resamples, after.size))]
    changes = (np.percentile(draws_after, levels, axis=1)
               / np.percentile(draws_before, levels, axis=1) - 1)
    low, high = np.percentile(changes, (2.5, 97.5), axis=1)
    return {level: Interval(float(estimate[i]), float(low[i]), float(high[i]))
            for i, level in enumerate(levels)}


def classify_shift(changes: Mapping[int, Interval]) -> str:
    """Return "typical" for a slower median, "tail" for slower rare frames, else "none"."""
    slower = [level for level, change in changes.items() if change.low > MIN_CHANGE[level]]
    return "typical" if 50 in slower else "tail" if slower else "none"


def bootstrap_mean(
    values: Sequence[float], resamples: int = 5000, seed: int = 0
) -> Interval | None:
    """Return the mean with its percentile bootstrap interval, or None without values."""
    if not values:
        return None
    sample, rng = np.asarray(values, dtype=float), np.random.default_rng(seed)
    means = sample[rng.integers(0, sample.size, (resamples, sample.size))].mean(axis=1)
    low, high = np.percentile(means, (2.5, 97.5))
    return Interval(float(sample.mean()), float(low), float(high))
