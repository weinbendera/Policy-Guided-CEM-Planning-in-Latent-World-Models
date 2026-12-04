"""The agent contract: what planning, imagination, training and evaluation need from an agent.

Code outside `agents/<name>/` uses only this interface, so a new agent plugs into the guided
planner (docs/algorithms.md §3) and the training loop without changes there.
"""

from __future__ import annotations

import abc

import torch

from pgcem.training import replay_buffer


class Agent(abc.ABC):
    """A goal-conditioned agent acting on latent histories z_{t−h+1:t} toward goal latents z_g."""

    @abc.abstractmethod
    def act(self, latent_history: torch.Tensor, goal_latents: torch.Tensor) -> torch.Tensor:
        """Deterministic actions, for acting on its own without planning.

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            goal_latents: z_g. Shape (B, D).

        Returns:
            Z-scored action blocks. Shape (B, A).
        """

    @abc.abstractmethod
    def sample_actions(
        self,
        latent_history: torch.Tensor,
        goal_latents: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Stochastic actions, for imagined rollouts, policy proposals and a_{t+H} in Eq. 10.

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            goal_latents: z_g. Shape (B, D).
            generator: Source of the noise.

        Returns:
            Z-scored action blocks. Shape (B, A).
        """

    @abc.abstractmethod
    def action_values(
        self,
        latent_history: torch.Tensor,
        actions: torch.Tensor,
        goal_latents: torch.Tensor,
    ) -> torch.Tensor:
        """The agent's value estimate Q(z, a, z_g), used as the terminal term of J (Eq. 10).

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            actions: a. Shape (B, A).
            goal_latents: z_g. Shape (B, D).

        Returns:
            Values. Shape (B,).
        """

    @abc.abstractmethod
    def update(
        self, batch: replay_buffer.Transitions, generator: torch.Generator
    ) -> dict[str, float]:
        """One training step on a replay minibatch.

        Args:
            batch: The minibatch.
            generator: Source of any noise the update needs.

        Returns:
            Scalars to log as `loss/<name>`.
        """

    @abc.abstractmethod
    def state_dict(self) -> dict[str, object]:
        """Everything needed to resume or to reload for planning: networks, optimizers."""

    @abc.abstractmethod
    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore from `state_dict`.

        Args:
            state: A dict produced by `state_dict`.
        """
