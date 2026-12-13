"""The planner that plugs into stable-worldmodel: CEM with optional agent guidance (§1, §3).

`GuidedCEMSolver` implements stable-worldmodel's `Solver` protocol (`configure`, `solve`,
`action_dim`, `n_envs`, `horizon`), so it replaces `CEMSolver` inside
`swm.policy.WorldModelPolicy` without touching upstream code. With no agent it must reproduce
`CEMSolver` 0.1.1 exactly.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_worldmodel.wm import lewm

from pgcem import world_model as world_model_lib
from pgcem.agents.base import agent as base_agent
from pgcem.environments.base import decision_state as base_decision_state
from pgcem.environments.base import env as base_env
from pgcem.planning import cem, guidance
from pgcem.planning import decision_states as decision_states_lib
from pgcem.training import rewards


class GuidedCEMSolver:
    """CEM with optional agent proposals and value scoring (docs/algorithms.md §3).

    Works with any `agents.base.agent.Agent`. The methods differ only in these arguments:
    baseline (no agent), proposals only (N_π > 0), critic only (`score_with_values`), guided
    (both). An agent acting alone does not use this class.

    Args:
        world_model: The frozen LeWM.
        environment: The task, which turns the info dict into a decision state.
        num_samples: N, candidates per iteration in total.
        num_elites: K.
        num_iterations: I.
        initial_action_std: σ₀.
        batch_size: Environments planned together. Upstream plans one at a time (1), which
            fixes the order of the noise draws, so keep 1 to reproduce `CEMSolver`.
        generator: Source of all sampling noise.
        device: Where planning runs.
        agent: The trained agent, or None for the baseline.
        history_size: h, the latents per decision state the agent was trained on; None without
            an agent.
        num_policy_samples: N_π, of the N candidates proposed by the agent (0 for none).
        score_with_values: Score by J (Eq. 10) with the agent's values; False scores by C
            (Eq. 1).
        discount: γ for J; required when `score_with_values` is set.
    """

    def __init__(
        self,
        world_model: lewm.LeWM,
        environment: base_env.Environment,
        num_samples: int,
        num_elites: int,
        num_iterations: int,
        initial_action_std: float,
        batch_size: int,
        generator: torch.Generator,
        device: str,
        agent: base_agent.Agent | None,
        history_size: int | None,
        num_policy_samples: int,
        score_with_values: bool,
        discount: float | None,
    ) -> None:
        if agent is None and (num_policy_samples > 0 or score_with_values):
            raise ValueError("Policy proposals and value scoring need an agent.")
        if agent is not None and history_size is None:
            raise ValueError("An agent needs the history size h it was trained on.")
        if score_with_values and discount is None:
            raise ValueError("Scoring by J (Eq. 10) needs the discount γ.")
        self.world_model = world_model
        self.environment = environment
        self.num_samples = num_samples  # N
        self.num_elites = num_elites  # K
        self.num_iterations = num_iterations  # I
        self.initial_action_std = initial_action_std  # σ₀
        self.batch_size = batch_size
        self.generator = generator
        self.device = device
        self.agent = agent
        self.history_size = history_size  # h
        self.num_policy_samples = num_policy_samples  # N_π
        self.score_with_values = score_with_values
        self.discount = discount  # γ
        self._dtype = next(world_model.parameters()).dtype
        self._num_envs: int | None = None
        self._primitive_action_dim: int | None = None
        self._plan_config: Any = None  # swm.PlanConfig, set by `configure`

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:  # noqa: ANN401
        """Receive the environment's action space and the `swm.PlanConfig` (Solver protocol).

        Args:
            action_space: The vectorized environment's action space.
            n_envs: Number of parallel environments.
            config: The `swm.PlanConfig` (horizon, receding_horizon, action_block, ...).
        """
        self._num_envs = n_envs
        self._primitive_action_dim = int(np.prod(action_space.shape[1:]))
        self._plan_config = config

    @property
    def action_dim(self) -> int:
        """A: primitive action dim × action_block."""
        action_dim = self._primitive_action_dim * self._plan_config.action_block  # A
        return action_dim

    @property
    def n_envs(self) -> int:
        """Number of parallel environments (name fixed by the Solver protocol)."""
        return self._num_envs

    @property
    def horizon(self) -> int:
        """H, in action blocks."""
        return self._plan_config.horizon

    def __call__(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """Forward to `solve`, as `CEMSolver` does.

        Args:
            info_dict: Observation, goal and state for each environment.
            init_action: Warm-start plan from the previous replan, or None.

        Returns:
            What `solve` returns.
        """
        outputs = self.solve(info_dict, init_action=init_action)
        return outputs

    def _initial_distribution(
        self, num_envs: int, init_action: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """μ from the warm start, zero-padded to H blocks (or all zeros), and σ = σ₀.

        As `CEMSolver.init_action_distrib` with `prepare_init_action` for a model that is not
        `Actionable` (LeWM is not).

        Args:
            num_envs: Environments being planned for.
            init_action: The previous plan's unexecuted blocks, or None. Shape (B, t, A).

        Returns:
            μ and σ on the planning device, each of shape (B, H, A).
        """
        planned_blocks = 0 if init_action is None else init_action.shape[1]
        padding = torch.zeros(num_envs, self.horizon - planned_blocks, self.action_dim)
        action_mean = padding if init_action is None else torch.cat([init_action, padding], 1)
        action_mean = action_mean.to(device=self.device, dtype=self._dtype)  # μ, (B, H, A)
        action_std = self.initial_action_std * torch.ones(
            num_envs, self.horizon, self.action_dim, dtype=self._dtype, device=self.device
        )  # σ, (B, H, A)
        return action_mean, action_std

    def _expand_infos(self, info_dict: dict, start: int, end: int) -> dict:
        """Slice environments [start, end) and repeat each entry for the N candidates.

        As `CEMSolver.solve`: floating tensors move to the model's dtype on the planning
        device; NumPy arrays are repeated along a new candidate axis.

        Args:
            info_dict: The policy's info dict, batched over environments.
            start: First environment of the batch.
            end: One past its last environment.

        Returns:
            Entries of shape (B, N, ...), where B = end − start.
        """
        expanded_infos = {}
        for key, value in info_dict.items():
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
        """Plan for every environment (§1; §3 with an agent).

        # PROPOSE once, then # SAMPLE, # EVALUATE, # SELECT and # REFIT, I times. Without an
        agent this is `CEMSolver.solve`, draw for draw. Policy proposals fill N_π of the N
        candidates in every iteration; with `score_with_values` the elites are the K highest J
        (Eq. 10) instead of the K lowest C (Eq. 1).

        Args:
            info_dict: Observation, goal and state for each environment, as `WorldModelPolicy`
                passes it.
            init_action: Warm-start plan, or None (μ starts at 0).

        Returns:
            At least `{"actions": μ}` with shape (n_envs, H, A), plus `costs` (the last
            iteration's mean elite C, or −J when scoring by J), as `CEMSolver`.
        """
        num_envs = len(next(iter(info_dict.values())))
        action_mean, action_std = self._initial_distribution(num_envs, init_action)
        num_gaussian_samples = self.num_samples - self.num_policy_samples  # N − N_π
        elite_costs: list[float] = []  # last iteration's mean elite cost, per environment

        for start in range(0, num_envs, self.batch_size):
            end = min(start + self.batch_size, num_envs)
            batch_infos = self._expand_infos(info_dict, start=start, end=end)
            batch_mean = action_mean[start:end]  # μ, (B, H, A)
            batch_std = action_std[start:end]  # σ, (B, H, A)
            if self.agent is not None:
                decision_states = decision_states_lib.decision_states_from_info(
                    world_model=self.world_model,
                    environment=self.environment,
                    info={key: value[start:end] for key, value in info_dict.items()},
                    history_size=self.history_size,
                    action_dim=self.action_dim,
                    device=self.device,
                )
            # PROPOSE
            if self.num_policy_samples > 0:
                proposed_plans = guidance.propose_policy_candidates(
                    world_model=self.world_model,
                    agent=self.agent,
                    decision_states=decision_states,
                    num_policy_samples=self.num_policy_samples,
                    horizon=self.horizon,
                    generator=self.generator,
                )  # (B, N_π, H, A)
            for _ in range(self.num_iterations):
                # SAMPLE
                candidates = cem.sample_gaussian_candidates(
                    action_mean=batch_mean,
                    action_std=batch_std,
                    num_samples=num_gaussian_samples,
                    generator=self.generator,
                )  # (B, N − N_π, H, A)
                if self.num_policy_samples > 0:
                    candidates = torch.cat([candidates, proposed_plans], dim=1)  # (B, N, H, A)
                # EVALUATE
                if self.score_with_values:
                    scores = self._planning_objective(
                        decision_states=decision_states, candidates=candidates
                    )  # J (Eq. 10), (B, N)
                else:
                    scores = self.world_model.get_cost(batch_infos, candidates)  # C (Eq. 1), (B, N)
                # SELECT
                elites = cem.select_elites(
                    candidates=candidates,
                    scores=scores,
                    num_elites=self.num_elites,
                    maximize=self.score_with_values,
                )  # (B, K, H, A)
                # REFIT
                batch_mean, batch_std = cem.refit_action_distribution(elites)
            action_mean[start:end] = batch_mean
            action_std[start:end] = batch_std
            elite_scores = torch.topk(
                scores, k=self.num_elites, dim=1, largest=self.score_with_values
            ).values  # (B, K)
            batch_costs = -elite_scores if self.score_with_values else elite_scores  # C or −J
            elite_costs.extend(batch_costs.mean(dim=1).cpu().tolist())

        outputs = {
            "actions": action_mean.detach().cpu(),
            "costs": elite_costs,
            "mean": [action_mean.detach().cpu()],
            "var": [action_std.detach().cpu()],  # σ, under stable-worldmodel's name
        }
        return outputs

    def _planning_objective(
        self,
        decision_states: base_decision_state.DecisionState,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        """J (Eq. 10) for each candidate: discounted latent progress plus the terminal value.

        J = Σ_{k=0}^{H−1} γ^k r_{t+k} + γ^H min(Q₁, Q₂)(ẑ_{t+H}, a_{t+H}, z_g),
        a_{t+H} ~ π(· | ẑ_{t+H}, z_g), the value at the plan's last h latents.

        Args:
            decision_states: Each environment's decision state (batch B).
            candidates: Candidate plans a_{t:t+H−1}. Shape (B, N, H, A).

        Returns:
            J. Shape (B, N).
        """
        batch_size, num_candidates = candidates.shape[:2]  # B, N
        predicted_latents = world_model_lib.rollout_latents(
            world_model=self.world_model,
            decision_states=decision_states,
            planned_actions=candidates,
        )  # ẑ_{t+1:t+H}, (B, N, H, D)
        latent_history = decision_states.latent_history.unsqueeze(1).expand(
            -1, num_candidates, -1, -1
        )  # z_{t−h+1:t}, (B, N, h, D)
        latent_path = torch.cat([latent_history, predicted_latents], dim=2)  # (B, N, h + H, D)
        goal_latents = decision_states.goal_latents[:, None, None]  # z_g, (B, 1, 1, D)
        predicted_rewards = rewards.latent_progress_rewards(
            latents=latent_path[:, :, -self.horizon - 1 : -1],
            next_latents=predicted_latents,
            goal_latents=goal_latents,
        )  # r_{t+k} (Eq. 3), (B, N, H)

        final_latent_history = latent_path[:, :, -self.history_size :].flatten(0, 1)  # (BN, h, D)
        flat_goal_latents = decision_states.goal_latents.repeat_interleave(num_candidates, dim=0)
        terminal_actions = self.agent.sample_actions(
            latent_history=final_latent_history,
            goal_latents=flat_goal_latents,
            generator=self.generator,
        )  # a_{t+H}, (BN, A)
        terminal_q_values = self.agent.action_values(
            latent_history=final_latent_history,
            actions=terminal_actions,
            goal_latents=flat_goal_latents,
        ).reshape(batch_size, num_candidates)  # min(Q₁, Q₂)(ẑ_{t+H}, a_{t+H}, z_g), (B, N)
        objective = guidance.planning_objective(
            predicted_rewards=predicted_rewards,
            terminal_q_values=terminal_q_values,
            discount=self.discount,
        )  # J, (B, N)
        return objective
