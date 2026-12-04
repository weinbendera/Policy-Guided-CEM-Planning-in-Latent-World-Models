"""The SAC agent: policy, twin critics, temperature, and its update (docs/algorithms.md §2).

(SAC; Haarnoja et al., 2018.) Implements `agents.base.agent.Agent`; its networks are in
`gaussian_policy.py` and `twin_critic.py`, its losses in `losses.py`.
"""

from __future__ import annotations

import torch
from torch import nn

from pgcem.agents.base import agent as base_agent
from pgcem.agents.sac import gaussian_policy, twin_critic
from pgcem.training import replay_buffer


def polyak_update(online: nn.Module, target: nn.Module, target_update_rate: float) -> None:
    """Move the target critics toward the online ones (Eq. 9).

    θ̄_i ← τ θ_i + (1 − τ) θ̄_i

    Args:
        online: The critics being trained (θ).
        target: The target critics (θ̄), updated in place.
        target_update_rate: τ.
    """
    raise NotImplementedError


class SACAgent(base_agent.Agent):
    """Policy, twin critics, target critics, temperature and their optimizers.

    Args:
        policy: π_φ.
        critics: Q₁, Q₂.
        target_critics: Q̄₁, Q̄₂, initialized as a copy of `critics`.
        discount: γ, per action block.
        learning_rate: Adam learning rate for every optimizer.
        target_update_rate: τ (Eq. 9).
        initial_temperature: α at the start of training.
        learn_temperature: Tune α by Eq. 8, as the spec does; False keeps it fixed (ablations).
        target_entropy: ℋ̄ = −A, used when `learn_temperature` is set.

    Attributes:
        policy: π_φ.
        critics: Q₁, Q₂.
        target_critics: Q̄₁, Q̄₂.
    """

    def __init__(
        self,
        policy: gaussian_policy.GaussianPolicy,
        critics: twin_critic.TwinCritic,
        target_critics: twin_critic.TwinCritic,
        discount: float,
        learning_rate: float,
        target_update_rate: float,
        initial_temperature: float,
        learn_temperature: bool,
        target_entropy: float,
    ) -> None:
        raise NotImplementedError

    @property
    def temperature(self) -> torch.Tensor:
        """α, the current entropy temperature."""
        raise NotImplementedError

    def act(self, latent_history: torch.Tensor, goal_latents: torch.Tensor) -> torch.Tensor:
        """The policy's mean action c · tanh(μ_φ) (`GaussianPolicy.mean_actions`).

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            goal_latents: z_g. Shape (B, D).

        Returns:
            Action blocks. Shape (B, A).
        """
        raise NotImplementedError

    def sample_actions(
        self,
        latent_history: torch.Tensor,
        goal_latents: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """A sample from π_φ (Eq. 4), without its log-probability.

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            goal_latents: z_g. Shape (B, D).
            generator: Source of ε.

        Returns:
            Action blocks. Shape (B, A).
        """
        raise NotImplementedError

    def action_values(
        self,
        latent_history: torch.Tensor,
        actions: torch.Tensor,
        goal_latents: torch.Tensor,
    ) -> torch.Tensor:
        """min(Q₁, Q₂)(z, a, z_g), the conservative estimate Eq. 10 uses.

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            actions: a. Shape (B, A).
            goal_latents: z_g. Shape (B, D).

        Returns:
            Values. Shape (B,).
        """
        raise NotImplementedError

    def update(
        self, batch: replay_buffer.Transitions, generator: torch.Generator
    ) -> dict[str, float]:
        """One gradient step on every component, in the spec's order.

        # UPDATE CRITICS (Eqs. 5–6), # UPDATE ACTOR (Eq. 7), # UPDATE TEMPERATURE (Eq. 8),
        # UPDATE TARGETS (Eq. 9).

        Args:
            batch: A replay minibatch.
            generator: Source of the policy's noise.

        Returns:
            Scalars to log: the three losses, α, mean Q and mean log π.
        """
        raise NotImplementedError

    def state_dict(self) -> dict[str, object]:
        """Networks, target critics, optimizers and α."""
        raise NotImplementedError

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore from `state_dict`.

        Args:
            state: A dict produced by `state_dict`.
        """
        raise NotImplementedError
