"""The simulator-state contract: resetting episodes and judging success."""

from __future__ import annotations

import abc

import numpy as np


class State(abc.ABC):
    """The simulator's physical state, batched over environments."""

    @classmethod
    @abc.abstractmethod
    def from_array(cls, array: np.ndarray) -> State:
        """Build from the env's flat state vector (the dataset's `state` column).

        Args:
            array: Flat states. Shape (B, state_dim).

        Returns:
            The state.
        """

    @abc.abstractmethod
    def to_array(self) -> np.ndarray:
        """The flat state vector the env's `_set_state` accepts. Shape (B, state_dim)."""

    @abc.abstractmethod
    def is_success(self, goal: State) -> np.ndarray:
        """Whether each state counts as reaching its goal, using the env's own test.

        Args:
            goal: The goal states.

        Returns:
            Success flags. Shape (B,), bool.
        """
