"""Goal-conditioned twin critics Q₁, Q₂ (docs/algorithms.md §2; SAC, Haarnoja et al., 2018).

Like the policy, they see the latent history z_{t−h+1:t} and the goal latent z_g.
"""

from __future__ import annotations

import torch
from torch import nn

from pgcem.agents.sac import gaussian_policy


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
        input_dim = (history_size + 1) * latent_dim + action_dim
        self.q_network_1 = gaussian_policy.mlp(  # Q₁
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            output_dim=1,
        )
        self.q_network_2 = gaussian_policy.mlp(  # Q₂
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            output_dim=1,
        )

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
        inputs = torch.cat([latent_history.flatten(start_dim=1), goal_latents, actions], dim=-1)
        q_values_1 = self.q_network_1(inputs).squeeze(-1)  # Q₁, (B,)
        q_values_2 = self.q_network_2(inputs).squeeze(-1)  # Q₂, (B,)
        return q_values_1, q_values_2
