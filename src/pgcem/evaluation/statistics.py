"""Statistics we report over seeds: 95% confidence intervals and tests against the baseline (§4)."""

from __future__ import annotations

import numpy as np


def confidence_interval_95(values: np.ndarray) -> tuple[float, float]:
    """Mean and 95% confidence half-width over seeds (Student's t, n − 1 degrees of freedom).

    Args:
        values: One value per seed, e.g. success rates. Shape (num_seeds,).

    Returns:
        The mean and the half-width, reported as mean ± half-width.
    """
    raise NotImplementedError


def compare_to_baseline(method_values: np.ndarray, baseline_values: np.ndarray) -> float:
    """p-value for a method against the baseline over seeds.

    A paired t-test by seed: each seed evaluates every method on the same 50 episodes.

    Args:
        method_values: One value per seed. Shape (num_seeds,).
        baseline_values: The baseline's values for the same seeds. Shape (num_seeds,).

    Returns:
        The p-value.
    """
    raise NotImplementedError
