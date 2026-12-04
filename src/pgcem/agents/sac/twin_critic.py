"""Goal-conditioned twin critics Q₁, Q₂ (docs/algorithms.md §2; SAC, Haarnoja et al., 2018).

Like the policy, they see the latent history z_{t−h+1:t} and the goal latent z_g.
"""

from __future__ import annotations

import torch
from torch import nn


class TwinCritic(nn.Module):
    """Two independent goal-conditioned Q-networks Q₁, Q₂.

    Args:
        latent_dim: D.
        history_size: h, latents per input.
        action_dim: A.
        hidden_dim: Width of each hidden layer.
        num_hidden_layers: Hidden layers in each MLP.
    """

    def __init__(
        self,
        latent_dim: int,
        history_size: int,
        action_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        latent_history: torch.Tensor,
        actions: torch.Tensor,
        goal_latents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Both critics' values.

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            actions: a_t. Shape (B, A).
            goal_latents: z_g. Shape (B, D).

        Returns:
            Q₁ and Q₂ at (z_{t−h+1:t}, a_t, z_g), each of shape (B,).
        """
        raise NotImplementedError
