"""Push-T evaluation metrics: success plus how far the block ended from its goal pose."""

from __future__ import annotations

import numpy as np

from pgcem.environments.base import metrics as base_metrics
from pgcem.environments.base import state as base_state
from pgcem.environments.pusht import state as pusht_state


class PushTEpisodeMetrics(base_metrics.EpisodeMetrics):
    """Success rate, final position and angle errors, and steps to success."""

    def compute(
        self,
        final_states: base_state.State,
        goal_states: base_state.State,
        episode_successes: np.ndarray,
        episode_lengths: np.ndarray,
    ) -> dict[str, float]:
        """Score Push-T episodes.

        Args:
            final_states: Last `PushTState` of each episode.
            goal_states: Goal `PushTState` of each episode.
            episode_successes: Success by `PushT.eval_state`. Shape (num_episodes,), bool.
            episode_lengths: Environment steps each episode took. Shape (num_episodes,).

        Returns:
            `success_rate` (fraction), `mean_position_error` (‖agent and block positions −
            goal's‖, the quantity the env thresholds at 20), `mean_angle_error` (wrapped block
            angle difference, radians; thresholded at π/9), `mean_steps_to_success` (over
            successful episodes; NaN when none succeeded).
        """
        if not isinstance(final_states, pusht_state.PushTState) or not isinstance(
            goal_states, pusht_state.PushTState
        ):
            raise TypeError("Push-T metrics need PushTState final and goal states.")
        episode_successes = np.asarray(episode_successes, dtype=bool)
        episode_lengths = np.asarray(episode_lengths)
        successful_lengths = episode_lengths[episode_successes]
        metrics = {
            "success_rate": float(episode_successes.mean()),
            "mean_position_error": float(final_states.position_errors(goal_states).mean()),
            "mean_angle_error": float(final_states.angle_errors(goal_states).mean()),
            "mean_steps_to_success": (
                float(successful_lengths.mean()) if len(successful_lengths) else float("nan")
            ),
        }
        return metrics

    @property
    def selection_metric(self) -> str:
        """`success_rate`."""
        name = "success_rate"
        return name

    @property
    def is_higher_better(self) -> bool:
        """True."""
        return True
