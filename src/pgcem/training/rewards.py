"""Rewards toward a goal latent: latent progress (Eq. 3) or latent distance (Eq. 11).

Agent-agnostic: any agent trained in imagination uses one, and the planner scores plans with the
same one (Eq. 10). Which one an agent trained with is its config's `reward.kind`.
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


REWARD_KINDS = ("progress", "distance")  # Eq. 3, Eq. 11


def latent_distance_rewards(
    next_latents: torch.Tensor, goal_latents: torch.Tensor, distance_scale: float
) -> torch.Tensor:
    """Reward for ending a block close to the goal in latent space (Eq. 11).

    r_t = −d(z_{t+1}, z_g) / s

    Unlike Eq. 3 it doesn't telescope, so a critic's value is highest near the goal rather than
    tracking the distance still to go (docs/handoff.md, finding 2).

    Args:
        next_latents: z_{t+1}, the latent after the block (predicted, inside imagination).
            Shape (..., D).
        goal_latents: z_g, the goal latent. Shape (..., D).
        distance_scale: s, dividing d so rewards are of order 1.

    Returns:
        r_t, 0 at the goal and negative elsewhere. Shape (...).
    """
    rewards = (
        -latent_distance(latents=next_latents, goal_latents=goal_latents) / distance_scale
    )  # r_t
    return rewards


def block_rewards(
    latents: torch.Tensor,
    next_latents: torch.Tensor,
    goal_latents: torch.Tensor,
    reward_kind: str,
    distance_scale: float | None,
) -> torch.Tensor:
    """r_t for one block by the agent's reward: Eq. 3 (`progress`) or Eq. 11 (`distance`).

    Args:
        latents: z_t. Shape (..., D).
        next_latents: z_{t+1}. Shape (..., D).
        goal_latents: z_g. Shape (..., D).
        reward_kind: `progress` or `distance`.
        distance_scale: s for Eq. 11; unused by Eq. 3.

    Returns:
        r_t. Shape (...).

    Raises:
        ValueError: If `reward_kind` is not one of `REWARD_KINDS`.
    """
    if reward_kind == "progress":
        rewards = latent_progress_rewards(
            latents=latents, next_latents=next_latents, goal_latents=goal_latents
        )
    elif reward_kind == "distance":
        rewards = latent_distance_rewards(
            next_latents=next_latents, goal_latents=goal_latents, distance_scale=distance_scale
        )
    else:
        raise ValueError(f"Unknown reward {reward_kind!r}; expected one of {REWARD_KINDS}.")
    return rewards
