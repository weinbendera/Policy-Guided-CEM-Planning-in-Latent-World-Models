"""Latent-progress reward toward a goal latent (docs/algorithms.md, Eq. 3).

Agent-agnostic: any agent trained in imagination uses it, and the planner scores plans with it
(Eq. 10).
"""

from __future__ import annotations

import torch


def latent_distance(latents: torch.Tensor, goal_latents: torch.Tensor) -> torch.Tensor:
    """Squared L2 distance d(z, z_g) = ‖z − z_g‖²₂ from each latent to its goal (Eq. 3).

    The baseline cost (Eq. 1) uses the same distance, so a plan's rewards sum to
    d(z_t, z_g) − d(ẑ_{t+H}, z_g): critic scoring is the baseline cost plus value beyond H.

    Args:
        latents: z, the latents to measure from. Shape (..., D).
        goal_latents: z_g, the goal latent for each. Shape (..., D).

    Returns:
        d(z, z_g) for each latent. Shape (...).
    """
    distances = (latents - goal_latents).square().sum(dim=-1)  # d(z, z_g), (...)
    return distances


def latent_progress_rewards(
    latents: torch.Tensor,
    next_latents: torch.Tensor,
    goal_latents: torch.Tensor,
) -> torch.Tensor:
    """Reward for moving toward the goal in latent space (Eq. 3).

    r_t = d(z_t, z_g) − d(z_{t+1}, z_g)

    Args:
        latents: z_t, the latent before the action block. Shape (..., D).
        next_latents: z_{t+1}, the latent after it (predicted, inside imagination). Shape (..., D).
        goal_latents: z_g, the goal latent. Shape (..., D).

    Returns:
        r_t, positive when the block moved closer to the goal. Shape (...).
    """
    rewards = latent_distance(latents=latents, goal_latents=goal_latents) - latent_distance(
        latents=next_latents, goal_latents=goal_latents
    )  # r_t, (...)
    return rewards
