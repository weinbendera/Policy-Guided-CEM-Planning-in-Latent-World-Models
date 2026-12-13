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
    def make_world(self, num_envs: int, max_episode_steps: int, image_size: int) -> swm.World:
        """Create the vectorized stable-worldmodel `World` for evaluation.

        Unseeded, as upstream: dataset evaluation resets every env to a dataset state.

        Args:
            num_envs: Parallel environments.
            max_episode_steps: Step limit per episode.
            image_size: Rendered frame size, matching the world model's input.

        Returns:
            The world, without a policy set.
        """

    @property
    @abc.abstractmethod
    def metrics(self) -> base_metrics.EpisodeMetrics:
        """How this task scores finished episodes, for validation and test alike."""

    @abc.abstractmethod
    def states_from_array(self, array: np.ndarray) -> base_state.State:
        """Wrap flat simulator states (the env's and the dataset's `state`) in this task's type.

        Args:
            array: Flat states. Shape (B, state_dim).

        Returns:
            The states, for `metrics` and for success tests.
        """

    @abc.abstractmethod
    def evaluation_callables(self) -> list[dict[str, Any]]:
        """The `World.evaluate` callables that reset each episode to a dataset state and goal."""

    @abc.abstractmethod
    def observation_from_info(self, info: dict[str, Any]) -> base_obs.Observation:
        """Wrap the info dict a solver receives in this task's observation type.

        `WorldModelPolicy` has already normalized and transformed it.

        Args:
            info: The batched info dict a solver receives.

        Returns:
            The observation.
        """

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

    @abc.abstractmethod
    def decision_state_from_dataset(
        self,
        world_model: lewm.LeWM,
        pixels: torch.Tensor,
        action_history: torch.Tensor,
        goal_pixels: torch.Tensor,
    ) -> base_decision_state.DecisionState:
        """Encode dataset windows into decision states, for training (§2, # SAMPLE START).

        Args:
            world_model: The frozen LeWM.
            pixels: o_{t−h+1:t} from `data.load_pixels`. Shape (B, h, 3, 224, 224).
            action_history: a_{t−h+1:t−1} from `data.load_action_history`. Shape (B, h − 1, A).
            goal_pixels: o_g, the hindsight goal frames. Shape (B, 1, 3, 224, 224).

        Returns:
            The decision states.
        """
