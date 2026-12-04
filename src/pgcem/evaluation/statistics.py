"""Statistics we report over seeds: 95% confidence intervals and tests against the baseline (§4)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def confidence_interval_95(values: np.ndarray) -> tuple[float, float]:
    """Mean and 95% confidence half-width over seeds (Student's t, n − 1 degrees of freedom).

    Args:
        values: One value per seed, e.g. success rates. Shape (num_seeds,).

    Returns:
        The mean and the half-width, reported as mean ± half-width (NaN for one seed).
    """
    values = np.asarray(values, dtype=np.float64)
    num_seeds = len(values)
    mean = float(values.mean())
    if num_seeds < 2:
        return mean, float("nan")
    standard_error = values.std(ddof=1) / np.sqrt(num_seeds)
    half_width = float(stats.t.ppf(0.975, df=num_seeds - 1) * standard_error)
    return mean, half_width


def compare_to_baseline(method_values: np.ndarray, baseline_values: np.ndarray) -> float:
    """p-value for a method against the baseline over seeds.

    A paired t-test by seed: each seed evaluates every method on the same 50 episodes.

    Args:
        method_values: One value per seed. Shape (num_seeds,).
        baseline_values: The baseline's values for the same seeds. Shape (num_seeds,).

    Returns:
        The p-value (NaN with fewer than two seeds or when every paired difference is zero).
    """
    differences = np.asarray(method_values, dtype=np.float64) - np.asarray(
        baseline_values, dtype=np.float64
    )
    if len(differences) < 2 or np.allclose(differences, differences[0]):
        return float("nan")
    p_value = float(stats.ttest_rel(method_values, baseline_values).pvalue)
    return p_value
