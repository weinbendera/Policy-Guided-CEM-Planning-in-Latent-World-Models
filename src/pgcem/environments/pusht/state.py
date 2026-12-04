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
        raise NotImplementedError

    def to_array(self) -> np.ndarray:
        """Flat states in the env's layout. Shape (B, 7)."""
        raise NotImplementedError

    def is_success(self, goal: base_state.State) -> np.ndarray:
        """The env's own test (`PushT.eval_state`), vectorized.

        Success when ‖(agent, block positions) − goal's‖ < 20 and the wrapped block-angle
        difference is < π/9.

        Args:
            goal: Goal states, a `PushTState`.

        Returns:
            Success flags. Shape (B,), bool.
        """
        raise NotImplementedError
