"""The planner that plugs into stable-worldmodel: CEM with optional agent guidance (§1, §3).

`GuidedCEMSolver` implements stable-worldmodel's `Solver` protocol (`configure`, `solve`,
`action_dim`, `n_envs`, `horizon`), so it replaces `CEMSolver` inside
`swm.policy.WorldModelPolicy` without touching upstream code. With no agent it must reproduce
`CEMSolver` 0.1.1 exactly.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import torch
from stable_worldmodel.wm import lewm

from pgcem.agents.base import agent as base_agent
from pgcem.environments.base import env as base_env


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
        generator: Source of all sampling noise.
        device: Where planning runs.
        agent: The trained agent, or None for the baseline.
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
        generator: torch.Generator,
        device: str,
        agent: base_agent.Agent | None,
        num_policy_samples: int,
        score_with_values: bool,
        discount: float | None,
    ) -> None:
        raise NotImplementedError

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:  # noqa: ANN401
        """Receive the environment's action space and the `swm.PlanConfig` (Solver protocol).

        Args:
            action_space: The vectorized environment's action space.
            n_envs: Number of parallel environments.
            config: The `swm.PlanConfig` (horizon, receding_horizon, action_block, ...).
        """
        raise NotImplementedError

    @property
    def action_dim(self) -> int:
        """A: primitive action dim × action_block."""
        raise NotImplementedError

    @property
    def n_envs(self) -> int:
        """Number of parallel environments (name fixed by the Solver protocol)."""
        raise NotImplementedError

    @property
    def horizon(self) -> int:
        """H, in action blocks."""
        raise NotImplementedError

    def __call__(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """Forward to `solve`, as `CEMSolver` does.

        Args:
            info_dict: Observation, goal and state for each environment.
            init_action: Warm-start plan from the previous replan, or None.

        Returns:
            What `solve` returns.
        """
        raise NotImplementedError

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """Plan for every environment: # SAMPLE, # PROPOSE, # EVALUATE, # SELECT, # REFIT, I times.

        Args:
            info_dict: Observation, goal and state for each environment, as `WorldModelPolicy`
                passes it.
            init_action: Warm-start plan, or None (μ starts at 0).

        Returns:
            At least `{"actions": μ}` with shape (n_envs, H, A), plus `costs`, as `CEMSolver`.
        """
        raise NotImplementedError
