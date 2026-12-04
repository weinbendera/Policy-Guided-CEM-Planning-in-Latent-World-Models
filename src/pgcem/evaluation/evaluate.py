"""Run evaluation episodes and score them; the one path for validation and test.

Environment- and agent-agnostic: any policy set on a stable-worldmodel `World`, scored by the
environment's own `EpisodeMetrics`. Test-time evaluation (`scripts/eval_planner.py`) and every
trainer's validation call `evaluate_policy`, so both judge a task the same way. The episode
protocol is upstream's (`lewm/eval.py`): start states from the offline dataset, the goal
`goal_offset_steps` later in the same episode, `eval_budget` environment steps.
"""

from __future__ import annotations

import pathlib

import numpy as np
import stable_worldmodel as swm

from pgcem.environments.base import env as base_env


def sample_evaluation_episodes(
    dataset: swm.data.HDF5Dataset,
    episode_indices: np.ndarray | None,
    num_episodes: int,
    goal_offset_steps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw start states the way `lewm/eval.py` does, from a split or from every episode.

    With `episode_indices` None this reproduces upstream exactly (all episodes), which is how
    the baseline is checked against the paper. Otherwise starts come only from the given
    split: `test` for reported results, `validation` during training.

    Args:
        dataset: The offline dataset the starts come from.
        episode_indices: Episodes to draw from (a split from `data.split_episodes`), or None
            for upstream's protocol.
        num_episodes: How many evaluation episodes.
        goal_offset_steps: Steps from start to goal; starts too close to an episode's end are
            excluded.
        rng: `np.random.default_rng(seed)`, seeded from the config.

    Returns:
        Episode index and start step of each evaluation episode, each of shape (num_episodes,).
    """
    raise NotImplementedError


def evaluate_policy(
    world: swm.World,
    environment: base_env.Environment,
    dataset: swm.data.HDF5Dataset,
    episode_indices: np.ndarray,
    start_steps: np.ndarray,
    goal_offset_steps: int,
    eval_budget: int,
    output_directory: pathlib.Path | None,
) -> dict[str, float]:
    """Play one episode per start state with the world's policy and score them.

    Calls `world.evaluate` with `environment.evaluation_callables()`, then scores the final
    and goal states with `environment.metrics`. With an output directory (test time), writes
    `metrics.json` and one video per episode there; validation passes None.

    Args:
        world: A `swm.World` with its policy set and one env per episode.
        environment: The task; supplies the reset callables and the metrics.
        dataset: The offline dataset the episodes start from.
        episode_indices: Dataset episode of each evaluation episode. Shape (num_episodes,).
        start_steps: Start step within each. Shape (num_episodes,).
        goal_offset_steps: Steps from start to goal.
        eval_budget: Environment steps per episode.
        output_directory: Where to write `metrics.json` and videos, or None.

    Returns:
        The environment's metrics (with `success_rate` as a fraction) and the planning time
        per decision in seconds.
    """
    raise NotImplementedError
