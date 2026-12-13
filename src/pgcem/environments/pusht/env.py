"""Push-T: push a T-shaped block to a target pose (stable-worldmodel's `swm/PushT-v1`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import stable_worldmodel as swm
import torch
from stable_worldmodel.wm import lewm

from pgcem.environments.base import env as base_env
from pgcem.environments.base import obs as base_obs
from pgcem.environments.pusht import decision_state as decision_state_lib
from pgcem.environments.pusht import metrics as pusht_metrics
from pgcem.environments.pusht import obs
from pgcem.environments.pusht import state as pusht_state


class PushTEnvironment(base_env.Environment):
    """Push-T as used by LeWM: 224×224 frames, 2-d positional actions in [−1, 1].

    Dataset `pusht_expert_train`, checkpoint `quentinll/lewm-pusht` (named in the configs).
    """

    @property
    def gym_id(self) -> str:
        """`swm/PushT-v1`."""
        name = "swm/PushT-v1"
        return name

    @property
    def primitive_action_dim(self) -> int:
        """2: the move of the agent's target position, relative and in [−1, 1]."""
        return 2

    def make_world(self, num_envs: int, max_episode_steps: int, image_size: int) -> swm.World:
        """`swm.World(env_name=gym_id, ...)`, as `lewm/eval.py` builds it.

        Args:
            num_envs: Parallel environments.
            max_episode_steps: Step limit; upstream uses 2 × eval_budget.
            image_size: 224.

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
    def metrics(self) -> pusht_metrics.PushTEpisodeMetrics:
        """`PushTEpisodeMetrics`."""
        episode_metrics = pusht_metrics.PushTEpisodeMetrics()
        return episode_metrics

    def states_from_array(self, array: np.ndarray) -> pusht_state.PushTState:
        """`PushTState.from_array`.

        Args:
            array: Flat states. Shape (B, 7).

        Returns:
            The states.
        """
        states = pusht_state.PushTState.from_array(array)
        return states

    def evaluation_callables(self) -> list[dict[str, Any]]:
        """Upstream's resets: `_set_state` from `state`, `_set_goal_state` from `goal_state`."""
        callables = [
            {"method": "_set_state", "args": {"state": {"value": "state"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
        ]
        return callables

    def observation_from_info(self, info: dict[str, Any]) -> obs.PushTObservation:
        """Delegate to `PushTObservation.from_info`.

        Args:
            info: The batched info dict a solver receives.

        Returns:
            The observation.
        """
        observation = obs.PushTObservation.from_info(info)
        return observation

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
        decision_state = decision_state_lib.PushTDecisionState.from_observation(
            world_model=world_model,
            observation=observation,
            action_history=action_history,
        )
        return decision_state

    def decision_state_from_dataset(
        self,
        world_model: lewm.LeWM,
        pixels: torch.Tensor,
        action_history: torch.Tensor,
        goal_pixels: torch.Tensor,
    ) -> decision_state_lib.PushTDecisionState:
        """Delegate to `PushTDecisionState.from_dataset_rows`.

        Args:
            world_model: The frozen LeWM.
            pixels: o_{t−h+1:t}. Shape (B, h, 3, 224, 224).
            action_history: a_{t−h+1:t−1}. Shape (B, h − 1, A).
            goal_pixels: o_g. Shape (B, 1, 3, 224, 224).

        Returns:
            The decision states.
        """
        decision_state = decision_state_lib.PushTDecisionState.from_dataset_rows(
            world_model=world_model,
            pixels=pixels,
            actions=action_history,
            goal_pixels=goal_pixels,
        )
        return decision_state
