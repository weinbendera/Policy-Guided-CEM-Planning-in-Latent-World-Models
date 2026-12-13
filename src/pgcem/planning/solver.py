"""The planner that plugs into stable-worldmodel: CEM with optional agent guidance (§1, §3).

`GuidedCEMSolver` implements stable-worldmodel's `Solver` protocol (`configure`, `solve`,
`action_dim`, `n_envs`, `horizon`), so it replaces `CEMSolver` inside
`swm.policy.WorldModelPolicy` without touching upstream code. With no agent it must reproduce
`CEMSolver` 0.1.1 exactly. `AgentSolver` is the same protocol for an agent acting alone.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_worldmodel.solver import utils as solver_utils
from stable_worldmodel.wm import lewm

from pgcem.agents.base import agent as base_agent
from pgcem.environments.base import decision_state as base_decision_state
from pgcem.environments.base import env as base_env
from pgcem.planning import cem, guidance

_logger = logging.getLogger(__name__)


def decision_states_from_info(
    world_model: lewm.LeWM,
    environment: base_env.Environment,
    info_dict: dict,
    device: str,
) -> base_decision_state.DecisionState:
    """Encode the planning policy's info dict into decision states for an agent.

    Args:
        world_model: The frozen LeWM.
        environment: The task, which builds its observation and decision state.
        info_dict: From `planning.policy.HistoryWorldModelPolicy`, with the `_history` keys and
            `action_history`.
        device: Where the world model runs.

    Returns:
        The decision states (batch: the info dict's environments).
    """
    tensors = {
        key: value.to(device=device, dtype=torch.float32)
        for key, value in info_dict.items()
        if torch.is_tensor(value) and value.is_floating_point()
    }
    observation = environment.observation_class.from_info(tensors)
    decision_states = environment.decision_state(
        world_model=world_model,
        observation=observation,
        action_history=tensors["action_history"],
    )
    return decision_states


class GuidedCEMSolver:
    """CEM with optional agent proposals and value scoring (docs/algorithms.md §3).

    Works with any `agents.base.agent.Agent`. The methods differ only in these arguments:
    baseline (no agent), proposals only (N_π > 0), critic only (`score_with_values`), guided
    (both). An agent acting alone uses `AgentSolver` instead.

    Scoring by C (Eq. 1) calls the model's own `get_cost`, as `CEMSolver` does. Scoring by J
    (Eq. 10) rolls candidates out with `world_model.rollout_latents` from the same context.

    Args:
        world_model: The frozen LeWM.
        environment: The task, which turns the info dict into a decision state.
        num_samples: N, candidates per iteration in total.
        num_elites: K.
        num_iterations: I.
        initial_action_std: σ₀.
        generator: Source of all sampling noise.
        device: Where planning runs.
        agent: The trained agent, or None for the baseline.
        num_policy_samples: N_π, of the N candidates proposed by the agent (0 for none).
        score_with_values: Score by J (Eq. 10) with the agent's values; False scores by C
            (Eq. 1).
        discount: γ for J; required when `score_with_values` is set.
        batch_size: Environments solved together. Upstream's 1 reproduces its random stream.
        context_size: Latents the predictor starts each plan from; upstream's planner uses 1.
        reward_kind: The agent's reward for J, `progress` (Eq. 3) or `distance` (Eq. 11);
            None without value scoring.
        distance_scale: s for Eq. 11; None otherwise.
        action_clip: Clip every candidate's z-scored actions to ±this, so CEM stays inside the
            data's action range; None for no clipping (upstream).
    """

    def __init__(
        self,
        world_model: lewm.LeWM,
        environment: base_env.Environment,
        num_samples: int,
        num_elites: int,
        num_iterations: int,
        initial_action_std: float,
        generator: torch.Generator,
        device: str,
        agent: base_agent.Agent | None,
        num_policy_samples: int,
        score_with_values: bool,
        discount: float | None,
        batch_size: int,
        context_size: int,
        reward_kind: str | None,
        distance_scale: float | None,
        action_clip: float | None,
    ) -> None:
        if (num_policy_samples > 0 or score_with_values) and agent is None:
            raise ValueError("Policy proposals and value scoring need an agent.")
        if score_with_values and (discount is None or reward_kind is None):
            raise ValueError("Value scoring needs the discount γ and the agent's reward.")
        self.world_model = world_model
        self.environment = environment
        self.num_samples = num_samples  # N
        self.num_elites = num_elites  # K
        self.num_iterations = num_iterations  # I
        self.initial_action_std = initial_action_std  # σ₀
        self.generator = generator
        self.device = device
        self.agent = agent
        self.num_policy_samples = num_policy_samples  # N_π
        self.score_with_values = score_with_values
        self.discount = discount  # γ
        self.batch_size = batch_size
        self.context_size = context_size
        self.reward_kind = reward_kind
        self.distance_scale = distance_scale  # s
        self.action_clip = action_clip
        self._dtype = next(world_model.parameters()).dtype

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:  # noqa: ANN401
        """Receive the environment's action space and the `swm.PlanConfig` (Solver protocol).

        Args:
            action_space: The vectorized environment's action space.
            n_envs: Number of parallel environments.
            config: The `swm.PlanConfig` (horizon, receding_horizon, action_block, ...).
        """
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._primitive_action_dim = int(np.prod(action_space.shape[1:]))

    @property
    def action_dim(self) -> int:
        """A: primitive action dim × action_block."""
        action_dim = self._primitive_action_dim * self._config.action_block  # A
        return action_dim

    @property
    def n_envs(self) -> int:
        """Number of parallel environments (name fixed by the Solver protocol)."""
        return self._n_envs

    @property
    def horizon(self) -> int:
        """H, in action blocks."""
        return self._config.horizon

    def __call__(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """Forward to `solve`, as `CEMSolver` does.

        Args:
            info_dict: Observation, goal and state for each environment.
            init_action: Warm-start plan from the previous replan, or None.

        Returns:
            What `solve` returns.
        """
        outputs = self.solve(info_dict=info_dict, init_action=init_action)
        return outputs

    def _initial_distribution(
        self, num_envs: int, init_action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """μ from the warm start (zero-padded to H) and σ = σ₀, as `CEMSolver`.

        Args:
            num_envs: Environments being planned for.
            init_action: Warm-start plan, already padded to H by `prepare_init_action`.

        Returns:
            μ and σ, each of shape (num_envs, H, A).
        """
        action_std = self.initial_action_std * torch.ones(  # σ₀, (B, H, A)
            [num_envs, self.horizon, self.action_dim], dtype=self._dtype
        )
        action_mean = init_action.to(self._dtype)  # μ, (B, H, A)
        return action_mean.to(self.device), action_std.to(self.device)

    def _expand_for_cost(self, info_dict: dict, start: int, end: int) -> dict:
        """One batch of the info dict, repeated over the N candidates, as `CEMSolver` does.

        The planning policy's `_history` keys are left out: the baseline cost never reads
        them.

        Args:
            info_dict: The full info dict.
            start: First environment of the batch.
            end: One past its last environment.

        Returns:
            The expanded info dict `get_cost` takes.
        """
        expanded_infos = {}
        for key, value in info_dict.items():
            if key.endswith("_history"):
                continue
            value_batch = value[start:end]
            if torch.is_tensor(value):
                target_dtype = self._dtype if value_batch.is_floating_point() else None
                value_batch = (
                    value_batch.to(device=self.device, dtype=target_dtype)
                    .unsqueeze(1)
                    .expand(end - start, self.num_samples, *value_batch.shape[1:])
                )
            elif isinstance(value, np.ndarray):
                value_batch = np.repeat(value_batch[:, None, ...], self.num_samples, axis=1)
            expanded_infos[key] = value_batch
        return expanded_infos

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """Plan for every environment: # SAMPLE, # PROPOSE, # EVALUATE, # SELECT, # REFIT, I times.

        Args:
            info_dict: Observation, goal and state for each environment, as `WorldModelPolicy`
                passes it.
            init_action: Warm-start plan, or None (μ starts at 0).

        Returns:
            At least `{"actions": μ}` with shape (n_envs, H, A), plus `costs`, as `CEMSolver`.
        """
        start_time = time.time()
        num_envs = len(next(iter(info_dict.values())))
        init_action = solver_utils.prepare_init_action(
            self.world_model,
            info_dict,
            init_action,
            self.horizon,
            n_envs=num_envs,
            action_dim=self.action_dim,
        )
        action_mean, action_std = self._initial_distribution(  # μ, σ, (B, H, A)
            num_envs=num_envs, init_action=init_action
        )
        decision_states = None
        if self.agent is not None:
            decision_states = decision_states_from_info(
                world_model=self.world_model,
                environment=self.environment,
                info_dict=info_dict,
                device=self.device,
            )
        num_gaussian_samples = self.num_samples - self.num_policy_samples  # N − N_π
        elite_scores = []
        for start in range(0, num_envs, self.batch_size):
            end = min(start + self.batch_size, num_envs)
            batch_mean = action_mean[start:end]
            batch_std = action_std[start:end]
            batch_states = None
            if decision_states is not None:
                batch_states = base_decision_state.DecisionState(
                    latent_history=decision_states.latent_history[start:end],
                    action_history=decision_states.action_history[start:end],
                    goal_latents=decision_states.goal_latents[start:end],
                )
            expanded_infos = None
            if not self.score_with_values:
                expanded_infos = self._expand_for_cost(info_dict=info_dict, start=start, end=end)

            # PROPOSE
            policy_candidates = None
            if self.num_policy_samples > 0:
                policy_candidates = guidance.propose_policy_candidates(  # (B, N_π, H, A)
                    world_model=self.world_model,
                    agent=self.agent,
                    decision_states=batch_states,
                    num_policy_samples=self.num_policy_samples,
                    horizon=self.horizon,
                    context_size=self.context_size,
                    generator=self.generator,
                )

            for _ in range(self.num_iterations):
                # SAMPLE
                candidates = cem.sample_gaussian_candidates(  # (B, N − N_π, H, A)
                    action_mean=batch_mean,
                    action_std=batch_std,
                    num_samples=num_gaussian_samples,
                    generator=self.generator,
                )
                if policy_candidates is not None:
                    candidates = torch.cat([candidates, policy_candidates], dim=1)  # (B, N, H, A)
                if self.action_clip is not None:  # keep every plan inside the data's actions
                    candidates = candidates.clamp(min=-self.action_clip, max=self.action_clip)

                # EVALUATE
                if self.score_with_values:
                    predicted_rewards, terminal_q_values = (
                        guidance.candidate_rewards_and_terminal_values(
                            world_model=self.world_model,
                            agent=self.agent,
                            decision_states=batch_states,
                            candidates=candidates,
                            context_size=self.context_size,
                            reward_kind=self.reward_kind,
                            distance_scale=self.distance_scale,
                            generator=self.generator,
                        )
                    )
                    scores = guidance.planning_objective(  # J, (B, N)
                        predicted_rewards=predicted_rewards,
                        terminal_q_values=terminal_q_values,
                        discount=self.discount,
                    )
                else:
                    scores = self.world_model.get_cost(expanded_infos, candidates)  # C, (B, N)

                # SELECT
                elites = cem.select_elites(  # (B, K, H, A)
                    candidates=candidates,
                    scores=scores,
                    num_elites=self.num_elites,
                    maximize=self.score_with_values,
                )

                # REFIT
                batch_mean, batch_std = cem.refit_action_distribution(elites)
                batch_elite_scores = torch.topk(
                    scores, k=self.num_elites, dim=1, largest=self.score_with_values
                ).values.mean(dim=1)

            action_mean[start:end] = batch_mean
            action_std[start:end] = batch_std
            elite_scores.extend(batch_elite_scores.cpu().tolist())

        outputs = {
            "actions": action_mean.detach().cpu(),
            "costs": elite_scores,  # mean elite C, or mean elite J when scoring by values
            "mean": [action_mean.detach().cpu()],
            "var": [action_std.detach().cpu()],
        }
        _logger.debug("CEM solve time: %.4f seconds", time.time() - start_time)
        return outputs


class AgentSolver:
    """The Solver protocol for an agent acting alone: its mean action, no search (§3 table).

    Closed loop: with `PlanConfig(horizon=1, receding_horizon=1)` the agent acts at every block
    from the current observation (docs/algorithms.md, Decisions: LeWM + SAC alone).

    Args:
        world_model: The frozen LeWM, for encoding observations.
        environment: The task, which turns the info dict into a decision state.
        agent: The trained agent; acts with `agent.act`.
        device: Where encoding runs.
    """

    def __init__(
        self,
        world_model: lewm.LeWM,
        environment: base_env.Environment,
        agent: base_agent.Agent,
        device: str,
    ) -> None:
        self.world_model = world_model
        self.environment = environment
        self.agent = agent
        self.device = device

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:  # noqa: ANN401
        """Receive the action space and `swm.PlanConfig` (Solver protocol); H must be 1.

        Args:
            action_space: The vectorized environment's action space.
            n_envs: Number of parallel environments.
            config: The `swm.PlanConfig`.

        Raises:
            ValueError: If the plan config does not act at every block.
        """
        if config.horizon != 1 or config.receding_horizon != 1:
            raise ValueError("An agent acting alone acts every block: set horizon = 1.")
        self._n_envs = n_envs
        self._config = config
        self._primitive_action_dim = int(np.prod(action_space.shape[1:]))

    @property
    def action_dim(self) -> int:
        """A: primitive action dim × action_block."""
        action_dim = self._primitive_action_dim * self._config.action_block  # A
        return action_dim

    @property
    def n_envs(self) -> int:
        """Number of parallel environments (name fixed by the Solver protocol)."""
        return self._n_envs

    @property
    def horizon(self) -> int:
        """H = 1: one block per decision."""
        return self._config.horizon

    def __call__(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """Forward to `solve`.

        Args:
            info_dict: Observation and goal for each environment.
            init_action: Ignored: nothing to warm-start.

        Returns:
            What `solve` returns.
        """
        outputs = self.solve(info_dict=info_dict, init_action=init_action)
        return outputs

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """The agent's deterministic action for every environment.

        Args:
            info_dict: From `planning.policy.HistoryWorldModelPolicy`.
            init_action: Ignored.

        Returns:
            `{"actions": a}` with shape (n_envs, 1, A).
        """
        decision_states = decision_states_from_info(
            world_model=self.world_model,
            environment=self.environment,
            info_dict=info_dict,
            device=self.device,
        )
        actions = self.agent.act(  # a_t = c · tanh(μ_φ), (B, A)
            latent_history=decision_states.latent_history,
            goal_latents=decision_states.goal_latents,
        )
        outputs = {"actions": actions.unsqueeze(1).detach().cpu()}
        return outputs
