"""Push-T decision state: what the planner and agents condition on.

Push-T sizes: D = 192, h = 3, A = 10 (5 primitive 2-d actions per block).
"""

from __future__ import annotations

import dataclasses

import torch
from stable_worldmodel.wm import lewm

from pgcem import world_model as world_model_lib
from pgcem.environments.base import decision_state as base_decision_state
from pgcem.environments.pusht import obs


@dataclasses.dataclass
class PushTDecisionState(base_decision_state.DecisionState):
    """Latent history, action history and goal latent for a batch of Push-T decisions."""

    @classmethod
    def from_observation(
        cls,
        world_model: lewm.LeWM,
        observation: obs.PushTObservation,
        action_history: torch.Tensor,
    ) -> PushTDecisionState:
        """Encode the frame history and the goal image with the frozen LeWM.

        Args:
            world_model: The frozen LeWM.
            observation: Frames o_{t−h+1:t} and goal image o_g.
            action_history: a_{t−h+1:t−1}. Shape (B, h − 1, A).

        Returns:
            The decision state.
        """
        decision_state = cls.from_dataset_rows(
            world_model=world_model,
            pixels=observation.pixels,
            actions=action_history,
            goal_pixels=observation.goal_pixels,
        )
        return decision_state

    @classmethod
    def from_dataset_rows(
        cls,
        world_model: lewm.LeWM,
        pixels: torch.Tensor,
        actions: torch.Tensor,
        goal_pixels: torch.Tensor,
    ) -> PushTDecisionState:
        """Encode dataset windows into decision states, for training (# SAMPLE START).

        Args:
            world_model: The frozen LeWM.
            pixels: o_{t−h+1:t} from `data.load_pixels`. Shape (B, h, 3, 224, 224).
            actions: The dataset's z-scored action blocks between those frames. Shape (B, h − 1, A).
            goal_pixels: o_g, the hindsight goal frames. Shape (B, 1, 3, 224, 224).

        Returns:
            The decision states.
        """
        latent_history = world_model_lib.encode_observations(  # z_{t−h+1:t}, (B, h, D)
            world_model=world_model, pixels=pixels
        )
        goal_latents = world_model_lib.encode_observations(  # z_g, (B, D)
            world_model=world_model, pixels=goal_pixels
        )[:, -1]
        decision_states = cls(
            latent_history=latent_history,
            action_history=actions.to(latent_history.device, latent_history.dtype),
            goal_latents=goal_latents,
        )
        return decision_states
