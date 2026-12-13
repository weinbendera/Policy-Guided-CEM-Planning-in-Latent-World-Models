"""The decision-state contract: what the planner and the policy condition on."""

from __future__ import annotations

import dataclasses

import torch


@dataclasses.dataclass
class DecisionState:
    """What the planner and the policy condition on at one decision, in latent space.

    The world model's predictor needs the last h latents and the h − 1 action blocks between
    them; the goal is a latent too. Environments subclass this to add their constructors.

    Attributes:
        latent_history: z_{t−h+1:t}. Shape (B, h, D).
        action_history: a_{t−h+1:t−1}, z-scored action blocks. Shape (B, h − 1, A).
        goal_latents: z_g. Shape (B, D).
    """

    latent_history: torch.Tensor  # z_{t−h+1:t}
    action_history: torch.Tensor  # a_{t−h+1:t−1}
    goal_latents: torch.Tensor  # z_g

    @property
    def latents(self) -> torch.Tensor:
        """z_t, the newest latent. Shape (B, D)."""
        newest_latents = self.latent_history[:, -1]  # z_t, (B, D)
        return newest_latents
