"""The metrics contract: how a task scores finished evaluation episodes.

Used for validation during training and for test-time evaluation alike, so both judge a task
the same way. The evaluation module stays task-agnostic and asks the environment for these.
"""

from __future__ import annotations

import abc

import numpy as np

from pgcem.environments.base import state as base_state


class EpisodeMetrics(abc.ABC):
    """Task-specific metrics over a batch of finished episodes."""

    @abc.abstractmethod
    def compute(
        self,
        final_states: base_state.State,
        goal_states: base_state.State,
        episode_successes: np.ndarray,
        episode_lengths: np.ndarray,
    ) -> dict[str, float]:
        """Score the episodes.

        Args:
            final_states: Each episode's last simulator state.
            goal_states: Each episode's goal state.
            episode_successes: Whether each episode reached its goal, by the env's own test.
                Shape (num_episodes,), bool.
            episode_lengths: Environment steps each episode took. Shape (num_episodes,).

        Returns:
            Metrics by name. Always includes `success_rate`, a fraction in [0, 1]
            (stable-worldmodel's `World.evaluate` reports a percentage: convert it).
        """

    @property
    def selection_metric(self) -> str:
        """The metric that picks the best checkpoint during validation."""
        raise NotImplementedError

    @property
    def is_higher_better(self) -> bool:
        """Whether a larger `selection_metric` is better."""
        raise NotImplementedError
