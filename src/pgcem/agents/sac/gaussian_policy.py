"""Goal-conditioned SAC policy π_φ (docs/algorithms.md §2, Eq. 4).

It acts on the latent history z_{t−h+1:t} (h = 3 in §2, the predictor's context, since one frame
shows no velocity; h is the config's, pending the open question in docs/algorithms.md) and the
goal latent z_g.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from pgcem.agents.sac import mlp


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
        self.action_scale = action_scale  # c
        self._log_std_bounds = log_std_bounds
        # The latent history and the goal, flattened into one input: (h + 1) · D.
        self._network = mlp.make_mlp(
            input_dim=(history_size + 1) * latent_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            output_dim=2 * action_dim,  # μ_φ and log σ_φ
        )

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
        inputs = torch.cat([latent_history.flatten(start_dim=1), goal_latents], dim=-1)
        policy_mean, log_policy_std = self._network(inputs).chunk(2, dim=-1)  # μ_φ, log σ_φ
        # DEVIATION: clamp log σ_φ to log_std_bounds; the spec leaves it unbounded.
        log_policy_std = log_policy_std.clamp(*self._log_std_bounds)
        policy_std = log_policy_std.exp()  # σ_φ, (B, A)
        return policy_mean, policy_std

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
        policy_mean, policy_std = self(latent_history, goal_latents)  # μ_φ, σ_φ, (B, A)
        noise = torch.randn(
            policy_mean.shape,
            generator=generator,
            device=policy_mean.device,
            dtype=policy_mean.dtype,
        )  # ε, (B, A)
        pre_tanh_actions = policy_mean + policy_std * noise  # u_t, (B, A)
        actions = self.action_scale * torch.tanh(pre_tanh_actions)  # a_t, (B, A)

        action_dim = actions.shape[-1]  # A
        # log N(u; μ_φ, σ_φ²), with (u − μ_φ) / σ_φ = ε
        gaussian_log_probabilities = (
            -0.5 * noise**2 - policy_std.log() - 0.5 * math.log(2 * math.pi)
        ).sum(dim=-1)  # (B,)
        # log(1 − tanh²(u)) = 2 (log 2 − u − softplus(−2u)), exact and stable for large |u|
        log_tanh_jacobians = 2 * (
            math.log(2) - pre_tanh_actions - nn.functional.softplus(-2 * pre_tanh_actions)
        )  # (B, A)
        log_probabilities = (
            gaussian_log_probabilities
            - log_tanh_jacobians.sum(dim=-1)
            - action_dim * math.log(self.action_scale)
        )  # log π_φ(a_t | z_{t−h+1:t}, z_g), (B,)
        return actions, log_probabilities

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
        policy_mean, _ = self(latent_history, goal_latents)  # μ_φ, (B, A)
        actions = self.action_scale * torch.tanh(policy_mean)  # c · tanh(μ_φ), (B, A)
        return actions
