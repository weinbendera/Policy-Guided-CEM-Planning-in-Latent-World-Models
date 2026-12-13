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
        next_latent_history = torch.cat(
            [self.latent_history[:, 1:], self.next_latents.unsqueeze(1)], dim=1
        )  # z_{t−h+2:t+1}, (B, h, D)
        return next_latent_history


class ReplayBuffer:
    """Fixed-capacity FIFO buffer of `Transitions`, stored as preallocated tensors.

    Args:
        capacity: Maximum number of transitions; the oldest are overwritten.
        latent_dim: D.
        history_size: h.
        action_dim: A.
        device: Where the tensors live.

    Attributes:
        capacity: Maximum number of transitions.
    """

    def __init__(
        self, capacity: int, latent_dim: int, history_size: int, action_dim: int, device: str
    ) -> None:
        self.capacity = capacity
        self._device = torch.device(device)
        self._storage = Transitions(
            latent_history=torch.empty(capacity, history_size, latent_dim, device=self._device),
            actions=torch.empty(capacity, action_dim, device=self._device),
            rewards=torch.empty(capacity, device=self._device),
            next_latents=torch.empty(capacity, latent_dim, device=self._device),
            goal_latents=torch.empty(capacity, latent_dim, device=self._device),
        )
        self._next_index = 0  # where the next transition goes
        self._size = 0

    def __len__(self) -> int:
        """Number of transitions currently stored."""
        return self._size

    def add(self, transitions: Transitions) -> None:
        """Append a batch of transitions, overwriting the oldest when full.

        Args:
            transitions: The batch to store.

        Raises:
            ValueError: If the batch is larger than the buffer.
        """
        num_transitions = len(transitions.rewards)
        if num_transitions > self.capacity:
            raise ValueError(
                f"A batch of {num_transitions} transitions does not fit in {self.capacity}."
            )
        indices = (
            self._next_index + torch.arange(num_transitions, device=self._device)
        ) % self.capacity
        for field in dataclasses.fields(Transitions):
            getattr(self._storage, field.name)[indices] = getattr(transitions, field.name).to(
                self._device
            )
        self._next_index = (self._next_index + num_transitions) % self.capacity
        self._size = min(self._size + num_transitions, self.capacity)

    def sample(self, batch_size: int, generator: torch.Generator) -> Transitions:
        """Sample a minibatch uniformly with replacement.

        Args:
            batch_size: B.
            generator: Source of the sampled indices.

        Returns:
            The minibatch.
        """
        indices = torch.randint(
            self._size, (batch_size,), generator=generator, device=self._device
        )  # (B,)
        batch = Transitions(
            **{
                field.name: getattr(self._storage, field.name)[indices]
                for field in dataclasses.fields(Transitions)
            }
        )
        return batch
