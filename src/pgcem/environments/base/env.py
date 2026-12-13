"""The environment contract: the task, its gymnasium environment and its dimensions."""

from __future__ import annotations

import abc
from typing import Any

import numpy as np
import stable_worldmodel as swm
import torch
from stable_worldmodel.wm import lewm

from pgcem.environments.base import decision_state as base_decision_state
from pgcem.environments.base import metrics as base_metrics
from pgcem.environments.base import obs as base_obs
from pgcem.environments.base import state as base_state


class Environment(abc.ABC):
    """One task: its gymnasium environment, dataset, world-model checkpoint and dimensions.

    Experiment values (episode counts, budgets) stay in the config; this class holds what is
    fixed by the task itself.
    """

    @property
    @abc.abstractmethod
    def gym_id(self) -> str:
        """The registered gymnasium id, e.g. `swm/PushT-v1`."""

    @property
    @abc.abstractmethod
    def primitive_action_dim(self) -> int:
        """Dimension of one environment action (before grouping into blocks)."""

    @abc.abstractmethod
    def make_world(
        self, num_envs: int, max_episode_steps: int, image_size: int, seed: int
    ) -> swm.World:
        """Create the vectorized stable-worldmodel `World` for evaluation.

        Args:
            num_envs: Parallel environments.
            max_episode_steps: Step limit per episode.
            image_size: Rendered frame size, matching the world model's input.
            seed: Environment seed.

        Returns:
            The world, without a policy set.
        """

    @property
    @abc.abstractmethod
    def state_class(self) -> type[base_state.State]:
        """The task's `State`, to read final and goal states from the info dict's `state`."""

    @property
    @abc.abstractmethod
    def observation_class(self) -> type[base_obs.Observation]:
        """The task's `Observation`, built from the planning policy's info dict."""

    @property
    @abc.abstractmethod
    def history_keys(self) -> tuple[str, ...]:
        """Info keys whose last h frames the planning policy tracks as `<key>_history`."""

    @property
    @abc.abstractmethod
    def metrics(self) -> base_metrics.EpisodeMetrics:
        """How this task scores finished episodes, for validation and test alike."""

    @abc.abstractmethod
    def simulate_plans(
        self,
        start_state: np.ndarray,
        goal_state: np.ndarray,
        primitive_actions: np.ndarray,
        frame_interval: int,
        image_size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Execute plans open loop in the real simulator, each from the same start.

        Every plan starts from `start_state`, reset as evaluation resets an episode, so plans
        don't interact. Frames are rendered as the evaluation world renders them. With T = 0 a
        plan only renders its start.

        Args:
            start_state: The start, in the dataset's `state` layout. Shape (state_dim,).
            goal_state: The goal, in the same layout. Shape (state_dim,).
            primitive_actions: Environment actions (not z-scored) of each plan.
                Shape (P, T, primitive action dim).
            frame_interval: Render a frame after every this many steps (one action block).
            image_size: Frame side in pixels, the world model's input size.

        Returns:
            The frame at the start and after each interval, shape (P, 1 + T // frame_interval,
            image_size, image_size, 3), uint8; and each plan's final state, shape
            (P, state_dim).
        """

    @abc.abstractmethod
    def evaluation_callables(self) -> list[dict[str, Any]]:
        """The `World.evaluate` callables that reset each episode to a dataset state and goal."""

    @abc.abstractmethod
    def decision_state(
        self,
        world_model: lewm.LeWM,
        observation: base_obs.Observation,
        action_history: torch.Tensor,
    ) -> base_decision_state.DecisionState:
        """Encode an observation into the decision state the planner and policy use.

        Args:
            world_model: The frozen LeWM.
            observation: The current observation, with its frame history and goal image.
            action_history: The h − 1 most recent z-scored action blocks. Shape (B, h − 1, A).

        Returns:
            The decision state.
        """
