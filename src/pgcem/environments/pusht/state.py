"""Push-T simulator state: agent position, block pose and agent velocity.

Layout of stable-worldmodel's `PushT` state vector (`env._get_obs`), also the dataset's `state`
column: [agent_x, agent_y, block_x, block_y, block_angle, agent_velocity_x, agent_velocity_y].
"""

from __future__ import annotations

import dataclasses

import numpy as np

from pgcem.environments.base import state as base_state

STATE_DIM = 7
POSITION_TOLERANCE = 20.0  # env.eval_state: agent and block positions within 20 of the goal
ANGLE_TOLERANCE = np.pi / 9  # env.eval_state: block angle within π/9 of the goal


@dataclasses.dataclass
class PushTState(base_state.State):
    """Batched Push-T states.

    Attributes:
        agent_positions: Agent (x, y). Shape (B, 2).
        block_positions: T-block (x, y). Shape (B, 2).
        block_angles: T-block angle in [0, 2π). Shape (B,).
        agent_velocities: Agent (v_x, v_y). Shape (B, 2).
    """

    agent_positions: np.ndarray
    block_positions: np.ndarray
    block_angles: np.ndarray
    agent_velocities: np.ndarray

    @classmethod
    def from_array(cls, array: np.ndarray) -> PushTState:
        """Split flat states into fields.

        Args:
            array: Flat states. Shape (B, 7).

        Returns:
            The state.
        """
        array = np.asarray(array, dtype=np.float64).reshape(-1, STATE_DIM)
        state = cls(
            agent_positions=array[:, 0:2],
            block_positions=array[:, 2:4],
            block_angles=array[:, 4],
            agent_velocities=array[:, 5:7],
        )
        return state

    def to_array(self) -> np.ndarray:
        """Flat states in the env's layout. Shape (B, 7)."""
        array = np.concatenate(
            [
                self.agent_positions,
                self.block_positions,
                self.block_angles[:, None],
                self.agent_velocities,
            ],
            axis=1,
        )
        return array

    def position_errors(self, goal: PushTState) -> np.ndarray:
        """‖(agent, block positions) − goal's‖, the quantity `PushT.eval_state` thresholds.

        Args:
            goal: Goal states.

        Returns:
            Position errors. Shape (B,).
        """
        position_differences = np.concatenate(
            [
                self.agent_positions - goal.agent_positions,
                self.block_positions - goal.block_positions,
            ],
            axis=1,
        )
        errors = np.linalg.norm(position_differences, axis=1)
        return errors

    def angle_errors(self, goal: PushTState) -> np.ndarray:
        """Wrapped block-angle difference to the goal, in radians, as `PushT.eval_state`.

        Args:
            goal: Goal states.

        Returns:
            Angle errors in [0, π]. Shape (B,).
        """
        angle_differences = np.abs(goal.block_angles - self.block_angles)
        errors = np.minimum(angle_differences, 2 * np.pi - angle_differences)
        return errors

    def is_success(self, goal: base_state.State) -> np.ndarray:
        """The env's own test (`PushT.eval_state`), vectorized.

        Success when ‖(agent, block positions) − goal's‖ < 20 and the wrapped block-angle
        difference is < π/9.

        Args:
            goal: Goal states, a `PushTState`.

        Returns:
            Success flags. Shape (B,), bool.
        """
        is_success = (self.position_errors(goal) < POSITION_TOLERANCE) & (
            self.angle_errors(goal) < ANGLE_TOLERANCE
        )
        return is_success

    def goal_errors(self, goal: base_state.State) -> np.ndarray:
        """Position error / 20 + angle error / (π/9): each term is 1 at its success threshold.

        Args:
            goal: Goal states, a `PushTState`.

        Returns:
            Goal errors. Shape (B,).
        """
        assert isinstance(goal, PushTState)
        goal_errors = (
            self.position_errors(goal) / POSITION_TOLERANCE
            + self.angle_errors(goal) / ANGLE_TOLERANCE
        )
        return goal_errors
