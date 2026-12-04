"""Push-T: push a T-shaped block to a target pose (stable-worldmodel's `swm/PushT-v1`)."""

from __future__ import annotations

from typing import Any

import stable_worldmodel as swm
import torch
from stable_worldmodel.wm import lewm

from pgcem.environments.base import env as base_env
from pgcem.environments.base import obs as base_obs
from pgcem.environments.pusht import decision_state as decision_state_lib
from pgcem.environments.pusht import metrics as pusht_metrics
from pgcem.environments.pusht import obs as pusht_obs
from pgcem.environments.pusht import state as pusht_state


class PushTEnvironment(base_env.Environment):
    """Push-T as used by LeWM: 224×224 frames, 2-d positional actions in [−1, 1].

    Dataset `pusht_expert_train`, checkpoint `quentinll/lewm-pusht` (named in the configs).
    """

    @property
    def gym_id(self) -> str:
        """`swm/PushT-v1`."""
        return "swm/PushT-v1"

    @property
    def primitive_action_dim(self) -> int:
        """2: the agent's target position."""
        return 2

    def make_world(
        self, num_envs: int, max_episode_steps: int, image_size: int, seed: int
    ) -> swm.World:
        """`swm.World(env_name=gym_id, ...)`, as `lewm/eval.py` builds it.

        Args:
            num_envs: Parallel environments.
            max_episode_steps: Step limit; upstream uses 2 × eval_budget.
            image_size: 224.
            seed: Environment seed. Unused, as upstream: every episode is reset to a dataset
                state, and Push-T's dynamics and rendering are deterministic.

        Returns:
            The world, without a policy set.
        """
        world = swm.World(
            env_name=self.gym_id,
            num_envs=num_envs,
            max_episode_steps=max_episode_steps,
            image_shape=(image_size, image_size),
        )
        return world

    @property
    def state_class(self) -> type[pusht_state.PushTState]:
        """`PushTState`."""
        return pusht_state.PushTState

    @property
    def observation_class(self) -> type[pusht_obs.PushTObservation]:
        """`PushTObservation`."""
        return pusht_obs.PushTObservation

    @property
    def history_keys(self) -> tuple[str, ...]:
        """`pixels` and `proprio`."""
        return ("pixels", "proprio")

    @property
    def metrics(self) -> pusht_metrics.PushTEpisodeMetrics:
        """`PushTEpisodeMetrics`."""
        return pusht_metrics.PushTEpisodeMetrics()

    def evaluation_callables(self) -> list[dict[str, Any]]:
        """Upstream's resets: `_set_state` from `state`, `_set_goal_state` from `goal_state`."""
        callables = [
            {"method": "_set_state", "args": {"state": {"value": "state"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
        ]
        return callables

    def decision_state(
        self,
        world_model: lewm.LeWM,
        observation: base_obs.Observation,
        action_history: torch.Tensor,
    ) -> decision_state_lib.PushTDecisionState:
        """Delegate to `PushTDecisionState.from_observation`.

        Args:
            world_model: The frozen LeWM.
            observation: A `PushTObservation`.
            action_history: a_{t−h+1:t−1}. Shape (B, h − 1, A).

        Returns:
            The decision state.
        """
        assert isinstance(observation, pusht_obs.PushTObservation)
        decision_state = decision_state_lib.PushTDecisionState.from_observation(
            world_model=world_model, observation=observation, action_history=action_history
        )
        return decision_state
