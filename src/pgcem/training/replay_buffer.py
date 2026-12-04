"""Replay buffer of imagined latent transitions, for any off-policy agent (algorithms.md §2)."""

from __future__ import annotations

import dataclasses

import torch


@dataclasses.dataclass
class Transitions:
    """A batch of imagined transitions (z_{t−h+1:t}, a_t, r_t, z_{t+1}, z_g).

    The next state's history is the current one shifted by one:
    z_{t−h+2:t+1} = concat(latent_history[:, 1:], next_latents).

    Attributes:
        latent_history: z_{t−h+1:t}. Shape (B, h, D).
        actions: a_t, z-scored action blocks. Shape (B, A).
        rewards: r_t (Eq. 3). Shape (B,).
        next_latents: z_{t+1}, predicted by the world model. Shape (B, D).
        goal_latents: z_g. Shape (B, D).
    """

    latent_history: torch.Tensor  # z_{t−h+1:t}
    actions: torch.Tensor  # a_t
    rewards: torch.Tensor  # r_t
    next_latents: torch.Tensor  # z_{t+1}
    goal_latents: torch.Tensor  # z_g

    @property
    def next_latent_history(self) -> torch.Tensor:
        """z_{t−h+2:t+1}, the next state's history. Shape (B, h, D)."""
        raise NotImplementedError


class ReplayBuffer:
    """Fixed-capacity FIFO buffer of `Transitions`, stored as preallocated tensors.

    Args:
        capacity: Maximum number of transitions; the oldest are overwritten.
        latent_dim: D.
        history_size: h.
        action_dim: A.
        device: Where the tensors live.
    """

    def __init__(
        self, capacity: int, latent_dim: int, history_size: int, action_dim: int, device: str
    ) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        """Number of transitions currently stored."""
        raise NotImplementedError

    def add(self, transitions: Transitions) -> None:
        """Append a batch of transitions, overwriting the oldest when full.

        Args:
            transitions: The batch to store.
        """
        raise NotImplementedError

    def sample(self, batch_size: int, generator: torch.Generator) -> Transitions:
        """Sample a minibatch uniformly with replacement.

        Args:
            batch_size: B.
            generator: Source of the sampled indices.

        Returns:
            The minibatch.
        """
        raise NotImplementedError
