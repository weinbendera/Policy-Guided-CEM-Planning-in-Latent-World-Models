"""Imagined rollouts: any agent acting inside the frozen world model (docs/algorithms.md §2)."""

from __future__ import annotations

import torch
from stable_worldmodel.wm import lewm

from pgcem.agents.base import agent as base_agent
from pgcem.environments.base import decision_state as base_decision_state
from pgcem.training import replay_buffer


def imagine_transitions(
    world_model: lewm.LeWM,
    agent: base_agent.Agent,
    decision_states: base_decision_state.DecisionState,
    num_steps: int,
    generator: torch.Generator,
) -> replay_buffer.Transitions:
    """Roll the policy forward through the world model and score each step (Eqs. 3, 4).

    For each of `num_steps` blocks: a_t from `agent.sample_actions`, ẑ_{t+1} from the predictor,
    r_t by Eq. 3.
    Runs without gradients. Imagined episodes run a fixed `num_steps` blocks (10 on Push-T) and
    never terminate: near the goal the progress reward is about 0.

    Args:
        world_model: The frozen LeWM.
        agent: The agent acting.
        decision_states: The start states with their hindsight goals z_g (batch B).
        num_steps: Action blocks to imagine per start state.
        generator: Source of the agent's noise.

    Returns:
        B × num_steps transitions, flattened for the replay buffer.
    """
    raise NotImplementedError
