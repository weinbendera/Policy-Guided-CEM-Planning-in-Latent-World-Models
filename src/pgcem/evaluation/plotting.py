"""Loading finished runs and plotting them, for `notebooks/` (docs/algorithms.md §4).

Runs are read from their directories (saved config plus `metrics.json`), never retyped.
"""

from __future__ import annotations

import dataclasses
import pathlib

import omegaconf
import pandas as pd
from matplotlib import figure


@dataclasses.dataclass
class RunResult:
    """One finished run.

    Attributes:
        run_directory: Where it was written.
        config: Its resolved config.
        metrics: Its `metrics.json`.
    """

    run_directory: pathlib.Path
    config: omegaconf.DictConfig
    metrics: dict[str, float]


def load_runs(root: pathlib.Path) -> list[RunResult]:
    """Load every finished run under `root` (e.g. `outputs/eval_planner/`).

    Args:
        root: Folder to search; runs are the folders holding a `metrics.json`.

    Returns:
        The runs, oldest first.
    """
    raise NotImplementedError


def success_rate_table(runs: list[RunResult]) -> pd.DataFrame:
    """Success rate per method as mean ± 95% CI over seeds, with p-values against the baseline.

    Args:
        runs: Evaluation runs, several seeds per method.

    Returns:
        One row per method: mean, CI half-width, number of seeds, p-value.
    """
    raise NotImplementedError


def plot_success_rates(table: pd.DataFrame) -> figure.Figure:
    """Bar chart of success rate per method with 95% CI error bars.

    Args:
        table: From `success_rate_table`.

    Returns:
        The figure.
    """
    raise NotImplementedError


def plot_success_vs_compute(runs: list[RunResult]) -> figure.Figure:
    """Success rate against imagined rollouts per decision (N × I), one line per method.

    Args:
        runs: Evaluation runs at several CEM budgets.

    Returns:
        The figure.
    """
    raise NotImplementedError


def save_figure(fig: figure.Figure, name: str) -> pathlib.Path:
    """Save a figure for the report as `figures/<name>.pdf` at the repository root.

    Args:
        fig: The figure.
        name: File name without extension.

    Returns:
        The path written.
    """
    raise NotImplementedError
