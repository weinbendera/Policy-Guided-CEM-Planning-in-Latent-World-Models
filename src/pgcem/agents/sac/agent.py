"""The SAC agent: policy, twin critics, temperature, and its update (docs/algorithms.md §2).

(SAC; Haarnoja et al., 2018.) Implements `agents.base.agent.Agent`; its networks are in
`gaussian_policy.py` and `twin_critic.py`, its losses in `losses.py`.
"""

from __future__ import annotations

import copy
import math

import omegaconf
import torch
from torch import nn

from pgcem.agents.base import agent as base_agent
from pgcem.agents.sac import gaussian_policy, losses, twin_critic
from pgcem.training import replay_buffer


def polyak_update(online: nn.Module, target: nn.Module, target_update_rate: float) -> None:
    """Move the target critics toward the online ones (Eq. 9).

    θ̄_i ← τ θ_i + (1 − τ) θ̄_i

    Args:
        online: The critics being trained (θ).
        target: The target critics (θ̄), updated in place.
        target_update_rate: τ.
    """
    with torch.no_grad():
        for online_parameter, target_parameter in zip(
            online.parameters(), target.parameters(), strict=True
        ):
            target_parameter.lerp_(online_parameter, target_update_rate)  # θ̄ + τ (θ − θ̄)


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
        self.policy = policy  # π_φ
        self.critics = critics  # Q₁, Q₂
        self.target_critics = target_critics  # Q̄₁, Q̄₂
        self.target_critics.load_state_dict(critics.state_dict())
        self.target_critics.requires_grad_(False)  # moved only by Eq. 9
        self.discount = discount  # γ
        self.target_update_rate = target_update_rate  # τ
        self.learn_temperature = learn_temperature
        self.target_entropy = target_entropy  # ℋ̄

        device = next(policy.parameters()).device
        # DEVIATION: the learnable parameter is log α, not α (see losses.temperature_loss).
        self._log_temperature = torch.tensor(
            math.log(initial_temperature), device=device, requires_grad=learn_temperature
        )  # log α
        self._policy_optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
        self._critic_optimizer = torch.optim.Adam(critics.parameters(), lr=learning_rate)
        self._temperature_optimizer = torch.optim.Adam([self._log_temperature], lr=learning_rate)

    @property
    def temperature(self) -> torch.Tensor:
        """α, the current entropy temperature."""
        temperature = self._log_temperature.exp()  # α
        return temperature

    def act(self, latent_history: torch.Tensor, goal_latents: torch.Tensor) -> torch.Tensor:
        """The policy's mean action c · tanh(μ_φ) (`GaussianPolicy.mean_actions`).

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            goal_latents: z_g. Shape (B, D).

        Returns:
            Action blocks. Shape (B, A).
        """
        with torch.no_grad():
            actions = self.policy.mean_actions(latent_history, goal_latents)  # (B, A)
        return actions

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
        with torch.no_grad():
            actions, _ = self.policy.sample(
                latent_history=latent_history, goal_latents=goal_latents, generator=generator
            )  # a ~ π_φ, (B, A)
        return actions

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
        with torch.no_grad():
            q_values_1, q_values_2 = self.critics(latent_history, actions, goal_latents)
            min_q_values = torch.minimum(q_values_1, q_values_2)  # min(Q₁, Q₂), (B,)
        return min_q_values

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
            Scalars to log: the three losses (`critic`, `actor`, `temperature`), α
            (`current_temperature`), mean Q and mean log π (its negation estimates the entropy,
            which Eq. 8 drives toward ℋ̄).
        """
        temperature = self.temperature.detach()  # α, fixed within this step

        # UPDATE CRITICS (Eqs. 5–6)
        with torch.no_grad():
            next_actions, next_log_probabilities = self.policy.sample(
                latent_history=batch.next_latent_history,
                goal_latents=batch.goal_latents,
                generator=generator,
            )  # a′ ~ π_φ(· | z_{t+1}, z_g), log π_φ(a′ | z_{t+1}, z_g), (B, A), (B,)
            next_target_q_values_1, next_target_q_values_2 = self.target_critics(
                batch.next_latent_history, next_actions, batch.goal_latents
            )  # Q̄₁, Q̄₂, (B,)
            next_min_target_q_values = torch.minimum(
                next_target_q_values_1, next_target_q_values_2
            )  # min_i Q̄_i(z_{t+1}, a′, z_g), (B,)
            critic_targets = losses.critic_targets(
                rewards=batch.rewards,
                next_min_target_q_values=next_min_target_q_values,
                next_log_probabilities=next_log_probabilities,
                discount=self.discount,
                temperature=temperature,
            )  # y, (B,)
        q_values_1, q_values_2 = self.critics(
            batch.latent_history, batch.actions, batch.goal_latents
        )  # Q₁, Q₂, (B,)
        critic_loss = losses.critic_loss(
            q_values_1=q_values_1, q_values_2=q_values_2, targets=critic_targets
        )  # L_Q
        self._critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self._critic_optimizer.step()

        # UPDATE ACTOR (Eq. 7)
        policy_actions, log_probabilities = self.policy.sample(
            latent_history=batch.latent_history,
            goal_latents=batch.goal_latents,
            generator=generator,
        )  # ã ~ π_φ(· | z_t, z_g), log π_φ(ã | z_t, z_g), (B, A), (B,)
        self.critics.requires_grad_(False)  # gradients flow into ã only
        policy_q_values_1, policy_q_values_2 = self.critics(
            batch.latent_history, policy_actions, batch.goal_latents
        )
        self.critics.requires_grad_(True)
        min_q_values = torch.minimum(
            policy_q_values_1, policy_q_values_2
        )  # min_i Q_i(z_t, ã, z_g), (B,)
        actor_loss = losses.actor_loss(
            log_probabilities=log_probabilities,
            min_q_values=min_q_values,
            temperature=temperature,
        )  # L_π
        self._policy_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self._policy_optimizer.step()

        # UPDATE TEMPERATURE (Eq. 8)
        temperature_loss = losses.temperature_loss(
            log_temperature=self._log_temperature,
            log_probabilities=log_probabilities.detach(),
            target_entropy=self.target_entropy,
        )  # L_α
        if self.learn_temperature:
            self._temperature_optimizer.zero_grad(set_to_none=True)
            temperature_loss.backward()
            self._temperature_optimizer.step()

        # UPDATE TARGETS (Eq. 9)
        polyak_update(
            online=self.critics,
            target=self.target_critics,
            target_update_rate=self.target_update_rate,
        )

        update_metrics = {
            "critic": critic_loss.item(),
            "actor": actor_loss.item(),
            "temperature": temperature_loss.item(),
            "current_temperature": self.temperature.item(),
            "mean_q": (0.5 * (q_values_1 + q_values_2)).mean().item(),
            "mean_log_probability": log_probabilities.mean().item(),
        }
        return update_metrics

    def state_dict(self) -> dict[str, object]:
        """Networks, target critics, optimizers and α."""
        state = {
            "policy": self.policy.state_dict(),
            "critics": self.critics.state_dict(),
            "target_critics": self.target_critics.state_dict(),
            "log_temperature": self._log_temperature.detach().clone(),  # log α
            "policy_optimizer": self._policy_optimizer.state_dict(),
            "critic_optimizer": self._critic_optimizer.state_dict(),
            "temperature_optimizer": self._temperature_optimizer.state_dict(),
        }
        return state

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore from `state_dict`.

        Args:
            state: A dict produced by `state_dict`.
        """
        self.policy.load_state_dict(state["policy"])
        self.critics.load_state_dict(state["critics"])
        self.target_critics.load_state_dict(state["target_critics"])
        with torch.no_grad():  # in place: the temperature optimizer holds this tensor
            self._log_temperature.copy_(state["log_temperature"])
        self._policy_optimizer.load_state_dict(state["policy_optimizer"])
        self._critic_optimizer.load_state_dict(state["critic_optimizer"])
        self._temperature_optimizer.load_state_dict(state["temperature_optimizer"])


def make_agent(config: omegaconf.DictConfig, action_dim: int, device: str) -> SACAgent:
    """Build the untrained agent a `configs/train_sac/` config describes.

    Training builds it here, and evaluation rebuilds it here from the run's saved config, so the
    networks always match their weights.

    Args:
        config: A train_sac config: `world_model`, `policy`, `critic` and `sac`.
        action_dim: A.
        device: Where the networks live.

    Returns:
        The agent, its target critics a copy of its critics.
    """
    policy = gaussian_policy.GaussianPolicy(
        latent_dim=config.world_model.latent_dim,
        history_size=config.world_model.history_size,
        action_dim=action_dim,
        hidden_dim=config.policy.hidden_dim,
        num_hidden_layers=config.policy.num_hidden_layers,
        action_scale=config.policy.action_scale,
        log_std_bounds=tuple(config.policy.log_std_bounds),
    ).to(device)  # π_φ
    critics = twin_critic.TwinCritic(
        latent_dim=config.world_model.latent_dim,
        history_size=config.world_model.history_size,
        action_dim=action_dim,
        hidden_dim=config.critic.hidden_dim,
        num_hidden_layers=config.critic.num_hidden_layers,
    ).to(device)  # Q₁, Q₂
    agent = SACAgent(
        policy=policy,
        critics=critics,
        target_critics=copy.deepcopy(critics),  # Q̄₁, Q̄₂
        discount=config.sac.discount,
        learning_rate=config.sac.learning_rate,
        target_update_rate=config.sac.target_update_rate,
        initial_temperature=config.sac.initial_temperature,
        learn_temperature=config.sac.learn_temperature,
        target_entropy=config.sac.target_entropy,
    )
    return agent
