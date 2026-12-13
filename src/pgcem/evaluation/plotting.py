"""Loading finished runs and plotting them, for `notebooks/` (docs/algorithms.md §4).

Runs are read from their directories (saved config plus `metrics.json`), never retyped.
Methods keep one color each, in the fixed order of `METHODS` (validated categorical palette).
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np
import omegaconf
import pandas as pd
from matplotlib import figure, ticker

from pgcem.evaluation import statistics

METHODS = ("baseline", "sac_only", "proposals_only", "critic_only", "guided_cem")
METHOD_LABELS = {
    "baseline": "LeWM + CEM",
    "sac_only": "LeWM + SAC",
    "proposals_only": "Proposals only",
    "critic_only": "Critic only",
    "guided_cem": "SAC-guided CEM",
}
METHOD_COLORS = {  # categorical slots 1-5, light mode
    "baseline": "#2a78d6",
    "sac_only": "#eb6834",
    "proposals_only": "#1baf7a",
    "critic_only": "#eda100",
    "guided_cem": "#e87ba4",
}
_TEXT_COLOR = "#3a3a38"
_GRID_COLOR = "#e4e3df"
_REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[3]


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
    runs = []
    for metrics_path in root.rglob("metrics.json"):
        run_directory = metrics_path.parent
        with open(metrics_path, encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
        with open(run_directory / "metadata.json", encoding="utf-8") as metadata_file:
            start_time = json.load(metadata_file)["start_time"]
        config = omegaconf.OmegaConf.load(run_directory / "config.yaml")
        runs.append((start_time, RunResult(run_directory, config, metrics)))
    runs.sort(key=lambda timed_run: timed_run[0])
    ordered_runs = [run for _, run in runs]
    return ordered_runs


def runs_frame(runs: list[RunResult]) -> pd.DataFrame:
    """One row per run: method, agent, goal offset, seed, the planner's settings, split, metrics.

    `agent` is the training experiment the run's agent came from (the parent folder of its
    `sac.run_directory`, e.g. `pusht`), or `none` for the baseline. `is_action_clipped` is whether
    CEM clamped its candidates to ±a_clip. Planner settings are 0 for SAC alone, which doesn't
    plan.

    Args:
        runs: From `load_runs`.

    Returns:
        The runs as a table.
    """
    rows = []
    for run in runs:
        config = run.config
        uses_planner = config.method != "sac_only"
        agent = (
            pathlib.Path(config.sac.run_directory).parent.name
            if config.sac.run_directory is not None
            else "none"
        )
        # Runs from before `cem.action_clip` existed (2026-12-12) have no such field: unclipped.
        is_action_clipped = "action_clip" in config.cem and config.cem.action_clip is not None
        rows.append(
            {
                "method": config.method,
                "agent": agent,
                "goal_offset_steps": config.evaluation.goal_offset_steps,
                "episode_split": config.evaluation.episode_split,
                "seed": config.seed,
                "num_samples": config.cem.num_samples if uses_planner else 0,  # N
                "num_policy_samples": config.cem.num_policy_samples if uses_planner else 0,
                "num_iterations": config.cem.num_iterations if uses_planner else 0,  # I
                "num_elites": config.cem.num_elites if uses_planner else 0,  # K
                "horizon": config.planning.horizon if uses_planner else 0,  # H
                "receding_horizon": config.planning.receding_horizon if uses_planner else 0,
                "is_action_clipped": uses_planner and is_action_clipped,
                "success_rate": run.metrics["success_rate"],
                "planning_seconds_per_decision": run.metrics["planning_seconds_per_decision"],
                "run_directory": str(run.run_directory),
            }
        )
    frame = pd.DataFrame(rows)
    return frame


def success_rate_table(runs: list[RunResult]) -> pd.DataFrame:
    """Success rate per method as mean ± 95% CI over seeds, with p-values against the baseline.

    One row per configuration: goal offset, method, agent, N, N_π, I, K, H, blocks executed per
    plan and clipping (so sweep runs and variants get their own rows). The p-value is a
    paired t-test by seed against the unclipped baseline at the same goal offset, N, I, K, H and
    blocks executed, over the seeds both have. Only runs on the test split count.

    Args:
        runs: Evaluation runs, several seeds per method.

    Returns:
        One row per method: mean, CI half-width, number of seeds, p-value.
    """
    frame = runs_frame(runs)
    frame = frame[frame.episode_split == "test"]
    keys = [
        "goal_offset_steps",
        "method",
        "agent",
        "num_samples",
        "num_policy_samples",
        "num_iterations",
        "num_elites",
        "horizon",
        "receding_horizon",
        "is_action_clipped",
    ]
    rows = []
    for (
        goal_offset_steps,
        method,
        agent,
        num_samples,
        num_policy_samples,
        num_iterations,
        num_elites,
        horizon,
        receding_horizon,
        is_action_clipped,
    ), group in frame.groupby(keys):
        by_seed = group.groupby("seed").success_rate.mean()
        mean, half_width = statistics.confidence_interval_95(by_seed.to_numpy())
        # SAC alone doesn't plan: compare it with the baseline's reported configuration.
        is_agent_alone = method == "sac_only"
        baseline_num_samples = 300 if is_agent_alone else num_samples  # N
        baseline_num_iterations = 30 if is_agent_alone else num_iterations  # I
        baseline_num_elites = 30 if is_agent_alone else num_elites  # K
        baseline_horizon = 5 if is_agent_alone else horizon  # H
        baseline_receding_horizon = 5 if is_agent_alone else receding_horizon
        baseline = (
            frame[
                (frame.method == "baseline")
                & (frame.goal_offset_steps == goal_offset_steps)
                & (frame.num_samples == baseline_num_samples)
                & (frame.num_iterations == baseline_num_iterations)
                & (frame.num_elites == baseline_num_elites)
                & (frame.horizon == baseline_horizon)
                & (frame.receding_horizon == baseline_receding_horizon)
                & ~frame.is_action_clipped
            ]
            .groupby("seed")
            .success_rate.mean()
        )
        shared_seeds = by_seed.index.intersection(baseline.index)
        is_reference = method == "baseline" and not is_action_clipped
        p_value = (
            float("nan")
            if is_reference
            else statistics.compare_to_baseline(
                method_values=by_seed[shared_seeds].to_numpy(),
                baseline_values=baseline[shared_seeds].to_numpy(),
            )
        )
        rows.append(
            {
                "goal_offset_steps": goal_offset_steps,
                "method": method,
                "agent": agent,
                "num_samples": num_samples,
                "num_policy_samples": num_policy_samples,
                "num_iterations": num_iterations,
                "num_elites": num_elites,
                "horizon": horizon,
                "receding_horizon": receding_horizon,
                "is_action_clipped": is_action_clipped,
                "mean_success_rate": mean,
                "ci95_half_width": half_width,
                "num_seeds": len(by_seed),
                "p_value_vs_baseline": p_value,
                "mean_planning_seconds": group.planning_seconds_per_decision.mean(),
            }
        )
    table = pd.DataFrame(rows)
    table["method_order"] = table.method.map(METHODS.index)
    table = table.sort_values(
        [
            "goal_offset_steps",
            "agent",
            "method_order",
            "num_samples",
            "num_policy_samples",
            "num_iterations",
            "horizon",
            "receding_horizon",
        ]
    ).drop(columns="method_order")
    table = table.reset_index(drop=True)
    return table


def main_configurations(table: pd.DataFrame, agent: str) -> pd.DataFrame:
    """The reported configuration of each method.

    N = 300, K = 30, I = 30, N_π ∈ {0, 15}, H = 5, all 5 blocks executed, unclipped.

    Args:
        table: From `success_rate_table`.
        agent: Which agent's runs to keep (a training experiment name, e.g. `pusht`); the
            baseline's are always kept.

    Returns:
        The rows of the reported configurations.
    """
    is_main = (
        table.num_samples.isin([0, 300])
        & table.num_policy_samples.isin([0, 15])
        & table.num_iterations.isin([0, 30])
        & table.num_elites.isin([0, 30])
        & table.horizon.isin([0, 5])
        & table.receding_horizon.isin([0, 5])
        & ~table.is_action_clipped
        & table.agent.isin(["none", agent])
    )
    main_table = table[is_main].reset_index(drop=True)
    return main_table


def _style_axes(axes: figure.Axes) -> None:
    """Recessive grid and spines, text in neutral ink.

    Args:
        axes: The axes to style.
    """
    axes.grid(axis="y", color=_GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(_GRID_COLOR)
    axes.tick_params(colors=_TEXT_COLOR, length=0)
    axes.yaxis.label.set_color(_TEXT_COLOR)
    axes.xaxis.label.set_color(_TEXT_COLOR)


def _legend_above(fig: figure.Figure, axes: figure.Axes, max_columns: int) -> None:
    """Put the axes' legend above the plot area, where it cannot cover data.

    Args:
        fig: The figure, laid out with `layout="constrained"`, which makes room for it.
        axes: The axes whose labelled artists the legend lists.
        max_columns: Most legend entries per row.
    """
    handles, labels = axes.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncols=min(len(labels), max_columns),
        frameon=False,
        fontsize=8,
    )


def plot_success_rates(table: pd.DataFrame, agent: str) -> figure.Figure:
    """Bar chart of success rate per method with 95% CI error bars, grouped by goal offset.

    Args:
        table: From `success_rate_table` (its reported configurations are plotted).
        agent: The agent whose guided runs to plot (a training experiment name).

    Returns:
        The figure.
    """
    main_table = main_configurations(table=table, agent=agent)
    goal_offsets = sorted(main_table.goal_offset_steps.unique())
    methods = [method for method in METHODS if method in set(main_table.method)]
    fig = figure.Figure(figsize=(7.5, 3.6), layout="constrained")
    axes = fig.add_subplot()
    bar_width = 0.8 / max(len(methods), 1)
    for method_index, method in enumerate(methods):
        rows = main_table[main_table.method == method].set_index("goal_offset_steps")
        positions = np.arange(len(goal_offsets)) + (method_index - (len(methods) - 1) / 2) * (
            bar_width
        )
        means = [100 * rows.mean_success_rate.get(goal, np.nan) for goal in goal_offsets]  # percent
        errors = [100 * rows.ci95_half_width.get(goal, np.nan) for goal in goal_offsets]
        axes.bar(
            positions,
            means,
            width=bar_width - 0.02,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
            edgecolor="white",
            linewidth=1.0,
        )
        axes.errorbar(
            positions, means, yerr=errors, fmt="none", ecolor=_TEXT_COLOR, capsize=2, linewidth=1
        )
        # Label each bar above its error bar, so the number never sits on the cap.
        for position, mean, error in zip(positions, means, errors, strict=True):
            if np.isnan(mean):
                continue
            axes.text(
                position,
                mean + np.nan_to_num(error) + 1.5,
                f"{mean:.0f}",
                ha="center",
                va="bottom",
                fontsize=7,
                color=_TEXT_COLOR,
            )
    axes.set_xticks(np.arange(len(goal_offsets)), [f"{goal} steps" for goal in goal_offsets])
    axes.set_xlabel("Goal offset (environment steps)")
    axes.set_ylabel("Success rate (%)")
    axes.set_ylim(0, 110)
    _style_axes(axes)
    _legend_above(fig=fig, axes=axes, max_columns=len(methods))
    return fig


def plot_success_vs_compute(runs: list[RunResult], agent: str) -> figure.Figure:
    """Success rate against imagined rollouts per decision (N × I), one line per method.

    Uses the unclipped 25-step-goal test runs with N_π ∈ {0, 15}, K = 30 (the compute study of E6
    and E11) and H = 5; error bars are 95% CIs over seeds.

    Args:
        runs: Evaluation runs at several CEM budgets.
        agent: The agent whose guided runs to plot (a training experiment name).

    Returns:
        The figure.
    """
    frame = runs_frame(runs)
    frame = frame[
        (frame.episode_split == "test")
        & frame.agent.isin(["none", agent])
        & (frame.method != "sac_only")
        & frame.num_policy_samples.isin([0, 15])
        & (frame.num_elites == 30)
        & (frame.horizon == 5)
        & (frame.receding_horizon == 5)
        & ~frame.is_action_clipped
        & (frame.goal_offset_steps == frame.goal_offset_steps.min())
    ]
    fig = figure.Figure(figsize=(5.5, 3.6), layout="constrained")
    axes = fig.add_subplot()
    for method in METHODS:
        method_frame = frame[frame.method == method]
        if method_frame.empty:
            continue
        rollouts, means, errors = [], [], []
        for (num_samples, num_iterations), group in method_frame.groupby(
            ["num_samples", "num_iterations"]
        ):
            mean, half_width = statistics.confidence_interval_95(
                group.groupby("seed").success_rate.mean().to_numpy()
            )
            rollouts.append(num_samples * num_iterations)  # N × I
            means.append(100 * mean)
            errors.append(100 * half_width)
        order = np.argsort(rollouts)  # N × I isn't monotonic in (N, I) order
        rollouts = np.asarray(rollouts)[order]
        means = np.asarray(means)[order]
        errors = np.asarray(errors)[order]
        axes.errorbar(
            rollouts,
            means,
            yerr=errors,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
            marker="o",
            markersize=5,
            linewidth=2,
            capsize=2,
        )
    axes.set_xscale("log")
    # Tick only the budgets that were run, so each tick sits under a point.
    budgets = sorted(set(frame.num_samples * frame.num_iterations))  # N × I values
    axes.set_xticks(budgets, labels=[f"{budget:,}" for budget in budgets])
    axes.xaxis.set_minor_locator(ticker.NullLocator())
    axes.set_xlabel("Imagined rollouts per decision, N × I (log scale)")
    axes.set_ylabel("Success rate (%)")
    _style_axes(axes)
    _legend_above(fig=fig, axes=axes, max_columns=3)
    return fig


def plot_success_vs_policy_samples(runs: list[RunResult], agent: str) -> figure.Figure:
    """Success rate against N_π, the policy-proposed candidates, for the proposal methods.

    Uses the unclipped 25-step-goal test runs at N = 300, K = 30, I = 30 and H = 5; error bars are
    95% CIs over seeds.

    Args:
        runs: Evaluation runs with several N_π.
        agent: The agent whose guided runs to plot (a training experiment name).

    Returns:
        The figure.
    """
    frame = runs_frame(runs)
    frame = frame[
        (frame.episode_split == "test")
        & frame.agent.isin(["none", agent])
        & (frame.num_samples == 300)
        & (frame.num_iterations == 30)
        & (frame.num_elites == 30)
        & (frame.horizon == 5)
        & (frame.receding_horizon == 5)
        & ~frame.is_action_clipped
        & (frame.goal_offset_steps == frame.goal_offset_steps.min())
        & frame.method.isin(["baseline", "proposals_only", "guided_cem"])
    ]
    fig = figure.Figure(figsize=(5.5, 3.6), layout="constrained")
    axes = fig.add_subplot()
    for method in ("proposals_only", "guided_cem"):
        method_frame = frame[frame.method == method]
        if method_frame.empty:
            continue
        counts, means, errors = [], [], []
        for num_policy_samples, group in method_frame.groupby("num_policy_samples"):
            mean, half_width = statistics.confidence_interval_95(
                group.groupby("seed").success_rate.mean().to_numpy()
            )
            counts.append(num_policy_samples)
            means.append(100 * mean)
            errors.append(100 * half_width)
        axes.errorbar(
            counts,
            means,
            yerr=errors,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
            marker="o",
            markersize=5,
            linewidth=2,
            capsize=2,
        )
    baseline = frame[frame.method == "baseline"]
    if not baseline.empty:
        baseline_mean = 100 * baseline.groupby("seed").success_rate.mean().mean()
        axes.axhline(
            baseline_mean,
            color=METHOD_COLORS["baseline"],
            linewidth=1.5,
            linestyle="--",
            label=f"{METHOD_LABELS['baseline']} (N_π = 0)",
        )
    proposal_counts = sorted(set(frame.num_policy_samples) - {0})  # N_π values
    axes.set_xticks(proposal_counts)
    axes.set_xlabel("Policy-proposed candidates N_π (of N = 300)")
    axes.set_ylabel("Success rate (%)")
    _style_axes(axes)
    _legend_above(fig=fig, axes=axes, max_columns=3)
    return fig


def plot_success_vs_goal_distance(table: pd.DataFrame, agent: str) -> figure.Figure:
    """Success rate against goal offset, one line per method (reported configurations).

    Args:
        table: From `success_rate_table`.
        agent: The agent whose guided runs to plot (a training experiment name).

    Returns:
        The figure.
    """
    main_table = main_configurations(table=table, agent=agent)
    fig = figure.Figure(figsize=(5.5, 3.6), layout="constrained")
    axes = fig.add_subplot()
    for method in METHODS:
        rows = main_table[main_table.method == method].sort_values("goal_offset_steps")
        if rows.empty:
            continue
        axes.errorbar(
            rows.goal_offset_steps,
            100 * rows.mean_success_rate,
            yerr=100 * rows.ci95_half_width,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
            marker="o",
            markersize=5,
            linewidth=2,
            capsize=2,
        )
    axes.set_xticks(sorted(main_table.goal_offset_steps.unique()))
    axes.set_xlabel("Goal offset (environment steps; budget = 2 × offset)")
    axes.set_ylabel("Success rate (%)")
    axes.set_ylim(0, 105)
    _style_axes(axes)
    _legend_above(fig=fig, axes=axes, max_columns=3)
    return fig


def save_figure(fig: figure.Figure, name: str) -> pathlib.Path:
    """Save a figure for the report as `figures/<name>.pdf` at the repository root.

    Args:
        fig: The figure.
        name: File name without extension.

    Returns:
        The path written.
    """
    figures_directory = _REPOSITORY_ROOT / "figures"
    figures_directory.mkdir(exist_ok=True)
    path = figures_directory / f"{name}.pdf"
    fig.savefig(path)
    return path


def plot_training_curves(metrics_csv: pathlib.Path) -> figure.Figure:
    """SAC training from its `metrics.csv`: reward, critic loss, entropy and validation success.

    Args:
        metrics_csv: A training run's `metrics.csv`.

    Returns:
        The figure, four panels sharing the iteration axis.
    """
    metrics = pd.read_csv(metrics_csv)
    panels = (
        ("train/mean_reward", "Mean imagined reward r_t"),
        ("loss/critic", "Critic loss L_Q"),
        ("loss/policy_entropy", "Policy entropy −log π"),
        ("validation/success_rate", "Validation success, SAC alone (%)"),
    )
    fig = figure.Figure(figsize=(9, 5.5), layout="constrained")
    axes_grid = fig.subplots(2, 2, sharex=True)
    for axes, (column, title) in zip(axes_grid.flat, panels, strict=True):
        series = metrics[["iteration", column]].dropna()
        values = 100 * series[column] if column == "validation/success_rate" else series[column]
        axes.plot(
            series.iteration,
            values,
            color=METHOD_COLORS["sac_only"],
            linewidth=1.5,
            marker="o" if column.startswith("validation/") else None,
            markersize=4,
        )
        if column == "loss/critic":
            axes.set_yscale("log")
        axes.set_title(title, fontsize=9, color=_TEXT_COLOR, loc="left")
        _style_axes(axes)
    for axes in axes_grid[-1]:
        axes.set_xlabel("Training iteration")
    return fig
