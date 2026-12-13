"""An agent acting alone, behind stable-worldmodel's `Solver` protocol (docs/algorithms.md §3).

`AgentSolver` replaces the planner inside `swm.policy.WorldModelPolicy`, so the agent sees the
same normalized, transformed observations as CEM and is scored by the same evaluation path.
Validation during training and the `sac_only` method both act through it.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_worldmodel.wm import lewm

from pgcem.agents.base import agent as base_agent
from pgcem.environments.base import env as base_env


class AgentSolver:
    """Each call returns the agent's deterministic action block `agent.act`: no planning.

    Use with `PlanConfig(horizon=1, receding_horizon=1)`, so the agent decides every block from
    a fresh observation.

    The decision state holds the frames the `World` gives the policy: one in stable-worldmodel
    0.1.1, so an agent trained on h > 1 latents cannot act here yet. How evaluation should
    supply more is the open question in docs/algorithms.md ("How many frames the decision state
    holds at evaluation"); until it is decided, a mismatch raises rather than pads.

    Args:
        world_model: The frozen LeWM.
        environment: The task, which turns the info dict into a decision state.
        agent: The trained agent.
        history_size: h, the latents per decision state the agent was trained on.
        device: Where the agent runs.
    """

    def __init__(
        self,
        world_model: lewm.LeWM,
        environment: base_env.Environment,
        agent: base_agent.Agent,
        history_size: int,
        device: str,
    ) -> None:
        self.world_model = world_model
        self.environment = environment
        self.agent = agent
        self.history_size = history_size  # h
        self.device = device
        self._dtype = next(world_model.parameters()).dtype
        self._num_envs: int | None = None
        self._primitive_action_dim: int | None = None
        self._plan_config: Any = None  # swm.PlanConfig, set by `configure`

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:  # noqa: ANN401
        """Receive the environment's action space and the `swm.PlanConfig` (Solver protocol).

        Args:
            action_space: The vectorized environment's action space.
            n_envs: Number of parallel environments.
            config: The `swm.PlanConfig`; its horizon and receding horizon must be 1.

        Raises:
            ValueError: If the plan config asks for more than one block per decision.
        """
        if config.horizon != 1 or config.receding_horizon != 1:
            raise ValueError("An agent acting alone decides one block at a time: set both to 1.")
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
        """H, in action blocks: 1."""
        return self._plan_config.horizon

    def __call__(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """Forward to `solve`, as `CEMSolver` does.

        Args:
            info_dict: Observation, goal and state for each environment.
            init_action: Unused: there is no plan to warm-start.

        Returns:
            The `solve` outputs.
        """
        outputs = self.solve(info_dict, init_action)
        return outputs

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """Encode each environment's observation and goal, then act with `agent.act`.

        Args:
            info_dict: Observation, goal and state for each environment, as `WorldModelPolicy`
                passes it.
            init_action: Unused.

        Returns:
            `{"actions": a}` with shape (n_envs, 1, A).

        Raises:
            ValueError: If the info holds a frame count other than the agent's h.
        """
        tensor_infos = {
            key: value.to(device=self.device, dtype=self._dtype)
            if torch.is_tensor(value) and value.is_floating_point()
            else value
            for key, value in info_dict.items()
        }
        num_envs, num_frames = tensor_infos["pixels"].shape[:2]  # every task's info has pixels
        if num_frames != self.history_size:
            raise ValueError(
                f"The agent needs h = {self.history_size} frames, the World gives {num_frames}: "
                "see the open question in docs/algorithms.md."
            )
        observation = self.environment.observation_from_info(tensor_infos)
        action_history = torch.zeros(
            num_envs, num_frames - 1, self.action_dim, device=self.device, dtype=self._dtype
        )  # a_{t−h+1:t−1}, (B, 0, A) with one frame
        decision_states = self.environment.decision_state(
            world_model=self.world_model,
            observation=observation,
            action_history=action_history,
        )
        actions = self.agent.act(
            latent_history=decision_states.latent_history,
            goal_latents=decision_states.goal_latents,
        )  # a_t, (B, A)
        outputs = {"actions": actions.unsqueeze(1).detach().cpu()}  # (B, 1, A)
        return outputs
