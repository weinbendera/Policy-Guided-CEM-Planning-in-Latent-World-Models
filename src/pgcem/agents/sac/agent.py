"""The SAC agent: policy, twin critics, temperature, and its update (docs/algorithms.md §2).

(SAC; Haarnoja et al., 2018.) Implements `agents.base.agent.Agent`; its networks are in
`gaussian_policy.py` and `twin_critic.py`, its losses in `losses.py`.
"""

from __future__ import annotations

import copy
import pathlib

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
            target_parameter.lerp_(online_parameter, target_update_rate)  # θ̄ ← τθ + (1 − τ)θ̄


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
        self.target_critics.requires_grad_(False)
        self.discount = discount  # γ
        self.target_update_rate = target_update_rate  # τ
        self.learn_temperature = learn_temperature
        self.target_entropy = target_entropy  # ℋ̄
        device = next(policy.parameters()).device
        self.log_temperature = (
            torch.tensor(  # log α
                float(initial_temperature), device=device
            )
            .log()
            .requires_grad_(learn_temperature)
        )
        self.policy_optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(critics.parameters(), lr=learning_rate)
        self.temperature_optimizer = torch.optim.Adam([self.log_temperature], lr=learning_rate)

    @property
    def temperature(self) -> torch.Tensor:
        """α, the current entropy temperature."""
        temperature = self.log_temperature.detach().exp()  # α
        return temperature

    def act(self, latent_history: torch.Tensor, goal_latents: torch.Tensor) -> torch.Tensor:
        """The policy's mean action c · tanh(μ_φ) (`GaussianPolicy.mean_actions`).

        Args:
            latent_history: z_{t−h+1:t}. Shape (B, h, D).
            goal_latents: z_g. Shape (B, D).

        Returns:
            Action blocks. Shape (B, A).
        """
        actions = self.policy.mean_actions(latent_history=latent_history, goal_latents=goal_latents)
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
        actions, _ = self.policy.sample(
            latent_history=latent_history, goal_latents=goal_latents, generator=generator
        )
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
        q_values_1, q_values_2 = self.critics(
            latent_history=latent_history, actions=actions, goal_latents=goal_latents
        )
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
            Scalars to log: the three losses, α, mean Q and mean log π.
        """
        temperature = self.temperature  # α, detached
        next_latent_history = batch.next_latent_history  # z_{t−h+2:t+1}, (B, h, D)

        # UPDATE CRITICS
        with torch.no_grad():
            next_actions, next_log_probabilities = self.policy.sample(  # a′, log π_φ(a′ | ·)
                latent_history=next_latent_history,
                goal_latents=batch.goal_latents,
                generator=generator,
            )
            next_target_q_values_1, next_target_q_values_2 = self.target_critics(
                latent_history=next_latent_history,
                actions=next_actions,
                goal_latents=batch.goal_latents,
            )
            critic_targets = losses.critic_targets(  # y, (B,)
                rewards=batch.rewards,
                next_min_target_q_values=torch.minimum(
                    next_target_q_values_1, next_target_q_values_2
                ),
                next_log_probabilities=next_log_probabilities,
                discount=self.discount,
                temperature=temperature,
            )
        q_values_1, q_values_2 = self.critics(
            latent_history=batch.latent_history,
            actions=batch.actions,
            goal_latents=batch.goal_latents,
        )
        critic_loss = losses.critic_loss(  # L_Q
            q_values_1=q_values_1, q_values_2=q_values_2, targets=critic_targets
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        # UPDATE ACTOR
        sampled_actions, log_probabilities = self.policy.sample(  # ã, log π_φ(ã | z_t, z_g)
            latent_history=batch.latent_history,
            goal_latents=batch.goal_latents,
            generator=generator,
        )
        self.critics.requires_grad_(False)  # gradients flow into ã only
        sampled_q_values_1, sampled_q_values_2 = self.critics(
            latent_history=batch.latent_history,
            actions=sampled_actions,
            goal_latents=batch.goal_latents,
        )
        self.critics.requires_grad_(True)
        actor_loss = losses.actor_loss(  # L_π
            log_probabilities=log_probabilities,
            min_q_values=torch.minimum(sampled_q_values_1, sampled_q_values_2),
            temperature=temperature,
        )
        self.policy_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.policy_optimizer.step()

        # UPDATE TEMPERATURE
        temperature_loss = losses.temperature_loss(  # L_α
            log_temperature=self.log_temperature,
            log_probabilities=log_probabilities.detach(),
            target_entropy=self.target_entropy,
        )
        if self.learn_temperature:
            self.temperature_optimizer.zero_grad(set_to_none=True)
            temperature_loss.backward()
            self.temperature_optimizer.step()

        # UPDATE TARGETS
        polyak_update(
            online=self.critics,
            target=self.target_critics,
            target_update_rate=self.target_update_rate,
        )

        metric_values = torch.stack(  # one device-to-host copy for every metric
            [
                critic_loss.detach(),
                actor_loss.detach(),
                temperature_loss.detach(),
                self.temperature,
                torch.minimum(q_values_1, q_values_2).detach().mean(),
                critic_targets.mean(),
                log_probabilities.detach().mean(),
            ]
        ).tolist()
        metric_names = (
            "critic",
            "actor",
            "temperature_loss",
            "temperature",
            "mean_q",
            "mean_critic_target",
            "mean_log_probability",
        )
        update_metrics = dict(zip(metric_names, metric_values, strict=True))
        update_metrics["policy_entropy"] = -update_metrics["mean_log_probability"]
        return update_metrics

    def state_dict(self) -> dict[str, object]:
        """Networks, target critics, optimizers and α."""
        state = {
            "policy": self.policy.state_dict(),
            "critics": self.critics.state_dict(),
            "target_critics": self.target_critics.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "temperature_optimizer": self.temperature_optimizer.state_dict(),
            "log_temperature": self.log_temperature.detach().clone(),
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
        self.policy_optimizer.load_state_dict(state["policy_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.temperature_optimizer.load_state_dict(state["temperature_optimizer"])
        with torch.no_grad():
            self.log_temperature.copy_(state["log_temperature"])


def build_sac_agent(config: omegaconf.DictConfig, action_dim: int, device: str) -> SACAgent:
    """Build the SAC agent a `configs/train_sac/` config describes, freshly initialized.

    Args:
        config: The training config (`world_model`, `policy`, `critic`, `sac`).
        action_dim: A.
        device: Where the networks live.

    Returns:
        The agent.
    """
    policy = gaussian_policy.GaussianPolicy(
        latent_dim=config.world_model.latent_dim,
        history_size=config.world_model.history_size,
        action_dim=action_dim,
        hidden_dim=config.policy.hidden_dim,
        num_hidden_layers=config.policy.num_hidden_layers,
        action_scale=config.policy.action_scale,
        log_std_bounds=tuple(config.policy.log_std_bounds),
    ).to(device)
    critics = twin_critic.TwinCritic(
        latent_dim=config.world_model.latent_dim,
        history_size=config.world_model.history_size,
        action_dim=action_dim,
        hidden_dim=config.critic.hidden_dim,
        num_hidden_layers=config.critic.num_hidden_layers,
    ).to(device)
    agent = SACAgent(
        policy=policy,
        critics=critics,
        target_critics=copy.deepcopy(critics),
        discount=config.sac.discount,
        learning_rate=config.sac.learning_rate,
        target_update_rate=config.sac.target_update_rate,
        initial_temperature=config.sac.initial_temperature,
        learn_temperature=config.sac.learn_temperature,
        target_entropy=config.sac.target_entropy,
    )
    return agent


def load_trained_agent(
    run_directory: pathlib.Path, checkpoint_name: str, action_dim: int, device: str
) -> tuple[SACAgent, omegaconf.DictConfig]:
    """Rebuild a trained agent from one checkpoint: its weights and the config saved with them.

    The training config comes from the checkpoint itself (`Trainer.save_checkpoint` stores it,
    resolved), not from the run's `config.yaml`, so a copied checkpoint is self-contained and the
    agent is always built with the settings (h, c, network sizes, γ) it was trained with.

    Args:
        run_directory: The `outputs/train_sac/...` run directory.
        checkpoint_name: e.g. `checkpoint_best.pt`.
        action_dim: A.
        device: Where the networks live.

    Returns:
        The agent with its networks in eval mode, and the config it was trained with. Checkpoints
        from before rewards were configurable get `reward.kind: progress` (Eq. 3), the only
        reward then.
    """
    checkpoint = torch.load(run_directory / checkpoint_name, map_location=device)
    training_config = omegaconf.OmegaConf.create(checkpoint["config"])
    if "reward" not in training_config:  # trained before rewards were configurable (2026-12-12)
        training_config.reward = {"kind": "progress", "distance_scale": None}  # Eq. 3
    agent = build_sac_agent(config=training_config, action_dim=action_dim, device=device)
    agent.load_state_dict(checkpoint["trainer_state"]["agent"])
    agent.policy.eval()
    agent.critics.eval()
    return agent, training_config
