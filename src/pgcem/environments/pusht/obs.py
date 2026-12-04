"""Push-T observations: rendered frames, the goal image and the agent's proprioception.

LeWM encodes pixels only; proprio is kept for analysis and for the normalizers upstream fits.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from pgcem.environments.base import obs as base_obs

PROPRIO_DIM = 4  # [agent_x, agent_y, agent_velocity_x, agent_velocity_y]


@dataclasses.dataclass
class PushTObservation(base_obs.Observation):
    """Batched Push-T observations with their frame history.

    Attributes:
        pixels: o_{t−h+1:t}, ImageNet-normalized frames. Shape (B, h, 3, 224, 224).
        goal_pixels: o_g, the goal image, normalized the same way. Shape (B, 1, 3, 224, 224).
        proprio: Agent position and velocity, z-scored. Shape (B, h, 4).
    """

    pixels: torch.Tensor  # o_{t−h+1:t}
    goal_pixels: torch.Tensor  # o_g
    proprio: torch.Tensor

    @classmethod
    def from_info(cls, info: dict[str, Any]) -> PushTObservation:
        """Build from the planning policy's info dict (`pixels_history`, `goal`, `proprio_history`).

        `planning.policy.HistoryWorldModelPolicy` adds the `_history` keys: the last h frames,
        one block apart, as LeWM's predictor sees them.

        Args:
            info: The batched info dict, already transformed and normalized by the policy.

        Returns:
            The observation.
        """
        observation = cls(
            pixels=info["pixels_history"],
            goal_pixels=info["goal"],
            proprio=info["proprio_history"],
        )
        return observation
