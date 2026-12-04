"""Goal-conditioned SAC policy π_φ (docs/algorithms.md §2, Eq. 4).

It acts on the latent history z_{t−h+1:t} (h = 3, the predictor's context; one frame shows no
velocity) and the goal latent z_g.
"""

from __future__ import annotations

import torch
from torch import nn


class GaussianPolicy(nn.Module):
    """Tanh-squashed Gaussian policy π_φ(a | z_{t−h+1:t}, z_g) over action blocks (Eq. 4).

    a_t = c · tanh(u_t), u_t = μ_φ + σ_φ ⊙ ε, ε ~ N(0, I)

    Actions live in the z-scored action space CEM searches in. c is the largest |z-scored
    action| in the dataset, so tanh's range covers the data.

    Args:
        latent_dim: D.
        history_size: h, latents per input.
        action_dim: A, the action-block dimension.
        hidden_dim: Width of each hidden layer.
        num_hidden_layers: Hidden layers in the MLP.
        action_scale: c, multiplies tanh(u).
        log_std_bounds: Clamp for log σ_φ. Not in the spec: mark the clamp `# DEVIATION:`.

    Attributes:
        action_scale: c.
    """

    def __init__(
        self,
        latent_dim: int,
        history_size: int,
        action_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
        action_scale: float,
        log_std_bounds: tuple[float, float],
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self, latent_history: torch.Tensor, goal_latents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and std of the pre-tanh Gaussian.

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            goal_latents: z_g. Shape (B, D).

        Returns:
            μ_φ and σ_φ, each of shape (B, A).
        """
        raise NotImplementedError

    def sample(
        self,
        latent_history: torch.Tensor,
        goal_latents: torch.Tensor,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized action sample and its log-probability (Eq. 4).

        log π_φ(a | z, z_g) = log N(u; μ_φ, σ_φ²) − Σ_i log(1 − tanh²(u_i)) − A log c

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            goal_latents: z_g. Shape (B, D).
            generator: Source of ε.

        Returns:
            a_t, shape (B, A), and log π_φ(a_t | z_{t−h+1:t}, z_g), shape (B,).
        """
        raise NotImplementedError

    def mean_actions(
        self, latent_history: torch.Tensor, goal_latents: torch.Tensor
    ) -> torch.Tensor:
        """Deterministic action c · tanh(μ_φ), for acting without sampling (SAC alone).

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            goal_latents: z_g. Shape (B, D).

        Returns:
            Action blocks. Shape (B, A).
        """
        raise NotImplementedError
