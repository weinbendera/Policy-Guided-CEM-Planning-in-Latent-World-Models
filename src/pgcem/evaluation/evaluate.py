"""Run evaluation episodes and score them; the one path for validation and test.

Environment- and agent-agnostic: any policy set on a stable-worldmodel `World`, scored by the
environment's own `EpisodeMetrics`. Test-time evaluation (`scripts/eval_planner.py`) and every
trainer's validation call `evaluate_policy`, so both judge a task the same way. The episode
protocol is upstream's (`lewm/eval.py`): start states from the offline dataset, the goal
`goal_offset_steps` later in the same episode, `eval_budget` environment steps.
"""

from __future__ import annotations

import json
import logging
import pathlib
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import stable_worldmodel as swm

from pgcem import data
from pgcem.environments.base import env as base_env

_logger = logging.getLogger(__name__)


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
    row_episodes = dataset.get_col_data(data.episode_column(dataset))
    row_steps = dataset.get_col_data("step_idx")
    episodes = np.unique(row_episodes)
    max_start_steps = data.episode_lengths(dataset, episodes) - goal_offset_steps - 1
    episode_to_max_start = np.full(int(episodes.max()) + 1, -1, dtype=np.int64)
    episode_to_max_start[episodes.astype(np.int64)] = max_start_steps
    is_valid = row_steps <= episode_to_max_start[row_episodes.astype(np.int64)]
    if episode_indices is not None:
        is_valid &= np.isin(row_episodes, episode_indices)
    valid_rows = np.nonzero(is_valid)[0]
    # As upstream: choose among all valid rows but the last, then sort for HDF5 indexing.
    chosen = rng.choice(len(valid_rows) - 1, size=num_episodes, replace=False)
    rows = np.sort(valid_rows[chosen])
    return row_episodes[rows], row_steps[rows]


def evaluate_policy(
    world: swm.World,
    environment: base_env.Environment,
    dataset: swm.data.HDF5Dataset,
    episode_indices: np.ndarray,
    start_steps: np.ndarray,
    goal_offset_steps: int,
    eval_budget: int,
    output_directory: pathlib.Path | None,
    save_videos: bool,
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
        save_videos: Whether to write the videos (into `output_directory/videos/`).

    Returns:
        The environment's metrics (with `success_rate` as a fraction) and the planning time
        per decision in seconds (`seconds_per_decision`: solver time per environment per
        replan; NaN for a policy without a `solver`).
    """
    # `World.evaluate` has no per-step hook, so wrap the two calls we need to observe on these
    # instances for the duration of the evaluation: the pool's `step` (when each episode
    # succeeded) and the policy's `solver.solve` (planning time).
    step_terminations: list[np.ndarray] = []  # one (num_episodes,) bool array per env step
    solve_seconds: list[float] = []
    planned_decisions: list[int] = []  # environments planned for in each solver call
    pool = world.envs
    solver = getattr(world.policy, "solver", None)

    def recording_step(*arguments: Any, **keywords: Any) -> tuple:  # noqa: ANN401
        """`EnvPool.step`, also recording which environments terminated."""
        outputs = type(pool).step(pool, *arguments, **keywords)
        step_terminations.append(np.asarray(outputs[2]).copy())
        return outputs

    def timed(solve: Callable[..., dict]) -> Callable[..., dict]:
        """Wrap `solve`, recording its duration and how many environments it planned for."""

        def timed_solve(info_dict: dict, *arguments: Any, **keywords: Any) -> dict:  # noqa: ANN401
            start_time = time.perf_counter()
            outputs = solve(info_dict, *arguments, **keywords)
            solve_seconds.append(time.perf_counter() - start_time)
            planned_decisions.append(len(next(iter(info_dict.values()))))
            return outputs

        return timed_solve

    pool.step = recording_step
    if solver is not None:
        solver.solve = timed(solver.solve)
    start_time = time.perf_counter()
    try:
        results = world.evaluate(
            dataset=dataset,
            episodes_idx=np.asarray(episode_indices).tolist(),
            start_steps=np.asarray(start_steps).tolist(),
            goal_offset=goal_offset_steps,
            eval_budget=eval_budget,
            callables=environment.evaluation_callables(),
            video=output_directory / "videos" if output_directory and save_videos else None,
        )
    finally:
        del pool.step
        if solver is not None:
            del solver.solve
    evaluation_seconds = time.perf_counter() - start_time

    episode_successes = np.asarray(results["episode_successes"], dtype=bool)
    terminations = np.stack(step_terminations)  # (steps run, num_episodes)
    first_success_steps = np.argmax(terminations, axis=0) + 1
    episode_lengths = np.where(episode_successes, first_success_steps, len(terminations))
    final_states = environment.states_from_array(world.infos["state"][:, -1])
    goal_states = environment.states_from_array(world.infos["goal_state"][:, -1])
    metrics = environment.metrics.compute(
        final_states=final_states,
        goal_states=goal_states,
        episode_successes=episode_successes,
        episode_lengths=episode_lengths,
    )
    metrics["seconds_per_decision"] = (
        sum(solve_seconds) / sum(planned_decisions) if planned_decisions else float("nan")
    )
    _logger.info(
        "Evaluated %d episodes in %.1fs: %s", len(episode_successes), evaluation_seconds, metrics
    )

    if output_directory is not None:
        record = {
            "metrics": metrics,
            "evaluation_seconds": evaluation_seconds,
            "episodes": [
                {
                    "episode": int(episode),
                    "start_step": int(start_step),
                    "success": bool(success),
                    "length": int(length),
                }
                for episode, start_step, success, length in zip(
                    episode_indices, start_steps, episode_successes, episode_lengths
                )
            ],
        }
        with open(output_directory / "metrics.json", "w") as metrics_file:
            json.dump(record, metrics_file, indent=2)
    return metrics
