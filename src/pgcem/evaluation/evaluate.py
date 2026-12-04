"""Run evaluation episodes and score them; the one path for validation and test.

Environment- and agent-agnostic: any policy set on a stable-worldmodel `World`, scored by the
environment's own `EpisodeMetrics`. Test-time evaluation (`scripts/eval_planner.py`) and every
trainer's validation call `evaluate_policy`, so both judge a task the same way. The episode
protocol is upstream's (`lewm/eval.py`): start states from the offline dataset, the goal
`goal_offset_steps` later in the same episode, `eval_budget` environment steps.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import numpy as np
import stable_worldmodel as swm

from pgcem import data
from pgcem.environments.base import env as base_env
from pgcem.planning import policy as policy_lib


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
    row_episodes = dataset.get_col_data(data.episode_column_name(dataset))
    row_steps = dataset.get_col_data("step_idx")
    unique_episodes = np.unique(row_episodes)
    episode_lengths = np.zeros(len(unique_episodes), dtype=np.int64)
    np.maximum.at(episode_lengths, np.searchsorted(unique_episodes, row_episodes), row_steps + 1)
    max_start_steps = episode_lengths - goal_offset_steps - 1
    row_max_start_steps = max_start_steps[np.searchsorted(unique_episodes, row_episodes)]
    is_valid_start = row_steps <= row_max_start_steps
    if episode_indices is not None:
        is_valid_start &= np.isin(row_episodes, episode_indices)
    valid_rows = np.nonzero(is_valid_start)[0]
    # As upstream: choose among all valid rows but the last (lewm/eval.py draws len − 1).
    chosen = rng.choice(len(valid_rows) - 1, size=num_episodes, replace=False)
    start_rows = np.sort(valid_rows[chosen])
    evaluation_episodes = row_episodes[start_rows]
    start_steps = row_steps[start_rows]
    return evaluation_episodes, start_steps


class _StateRecorder:
    """Wraps the world's policy to record the simulator state the policy sees at each step.

    Args:
        policy: The policy that acts.
    """

    def __init__(self, policy: swm.policy.BasePolicy) -> None:
        self.policy = policy
        self.states: list[np.ndarray] = []  # (num_envs, state_dim) per step
        self.policy_seconds = 0.0

    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:  # noqa: ANN401
        """Record `info_dict["state"]`, then act.

        Args:
            info_dict: The world's stacked info dict.
            **kwargs: Passed to the policy.

        Returns:
            The policy's actions.
        """
        self.states.append(np.array(info_dict["state"][:, -1], dtype=np.float64))
        start_time = time.time()
        actions = self.policy.get_action(info_dict, **kwargs)
        self.policy_seconds += time.time() - start_time
        return actions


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
    `metrics.json` (with per-episode results) and, if `save_videos`, one video per episode
    there; validation passes None.

    Args:
        world: A `swm.World` with its policy set and one env per episode. The policy is a
            `planning.policy.HistoryWorldModelPolicy`.
        environment: The task; supplies the reset callables and the metrics.
        dataset: The offline dataset the episodes start from.
        episode_indices: Dataset episode of each evaluation episode. Shape (num_episodes,).
        start_steps: Start step within each. Shape (num_episodes,).
        goal_offset_steps: Steps from start to goal.
        eval_budget: Environment steps per episode.
        output_directory: Where to write `metrics.json` and videos, or None.
        save_videos: Whether to write the videos.

    Returns:
        The environment's metrics (with `success_rate` as a fraction), the planning time per
        decision and the evaluation's wall time in seconds.
    """
    planning_policy = world.policy
    assert isinstance(planning_policy, policy_lib.HistoryWorldModelPolicy)
    recorder = _StateRecorder(planning_policy)
    world.policy = recorder
    video_directory = None
    if output_directory is not None and save_videos:
        video_directory = output_directory / "videos"
        video_directory.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    try:
        results = world.evaluate(
            dataset=dataset,
            episodes_idx=np.asarray(episode_indices).tolist(),
            start_steps=np.asarray(start_steps).tolist(),
            goal_offset=goal_offset_steps,
            eval_budget=eval_budget,
            callables=environment.evaluation_callables(),
            video=video_directory,
        )
    finally:
        world.policy = planning_policy
    evaluation_seconds = time.time() - start_time

    final_state_array = np.array(world.infos["state"][:, -1], dtype=np.float64)
    goal_state_array = np.array(world.infos["goal_state"][:, -1], dtype=np.float64)
    goal_states = environment.state_class.from_array(goal_state_array)
    final_states = environment.state_class.from_array(final_state_array)
    episode_successes = np.asarray(results["episode_successes"], dtype=bool)

    # States after 0, 1, ..., eval_budget steps; frozen once an episode ends.
    trajectory = np.stack([*recorder.states, final_state_array])  # (T + 1, num_episodes, S)
    is_success_by_step = np.stack(
        [
            environment.state_class.from_array(states).is_success(goal_states)
            for states in trajectory
        ]
    )  # (T + 1, num_episodes)
    first_success_steps = np.where(
        is_success_by_step.any(axis=0), is_success_by_step.argmax(axis=0), eval_budget
    )
    metrics = environment.metrics.compute(
        final_states=final_states,
        goal_states=goal_states,
        episode_successes=episode_successes,
        episode_lengths=first_success_steps,
    )
    num_decision_times = len(planning_policy.decision_seconds)
    metrics["planning_seconds_per_decision"] = (
        float(np.mean(planning_policy.decision_seconds)) if num_decision_times else float("nan")
    )
    metrics["evaluation_seconds"] = evaluation_seconds

    if output_directory is not None:
        output_directory.mkdir(parents=True, exist_ok=True)
        metrics_record = {
            **metrics,
            "episodes": {
                "episode_indices": np.asarray(episode_indices).tolist(),
                "start_steps": np.asarray(start_steps).tolist(),
                "successes": episode_successes.tolist(),
                "steps_to_success": first_success_steps.tolist(),
            },
        }
        with open(output_directory / "metrics.json", "w", encoding="utf-8") as metrics_file:
            json.dump(metrics_record, metrics_file, indent=2)
    return metrics
