"""What a trained agent adds to CEM: proposals and value scoring (docs/algorithms.md §3)."""

from __future__ import annotations

import torch
from stable_worldmodel.wm import lewm

from pgcem.agents.base import agent as base_agent
from pgcem.environments.base import decision_state as base_decision_state


def propose_policy_candidates(
    world_model: lewm.LeWM,
    agent: base_agent.Agent,
    decision_states: base_decision_state.DecisionState,
    num_policy_samples: int,
    horizon: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Candidate plans from rolling the agent through the world model (# PROPOSE).

    Drawn once per planning call and kept in every CEM iteration, as TD-MPC2 does: the solver
    calls this once per `solve`.

    Args:
        world_model: The frozen LeWM.
        agent: Its `sample_actions` picks each block.
        decision_states: Where each environment's plan starts, with its goal z_g (batch B).
        num_policy_samples: N_π.
        horizon: H.
        generator: Source of the agent's noise.

    Returns:
        Policy-proposed plans. Shape (B, N_π, H, A).
    """
    raise NotImplementedError


def planning_objective(
    predicted_rewards: torch.Tensor,
    terminal_q_values: torch.Tensor,
    discount: float,
) -> torch.Tensor:
    """Critic-scored planning objective for guided CEM (Eq. 10).

    J = Σ_{k=0}^{H-1} γ^k r_{t+k} + γ^H min(Q₁, Q₂)(ẑ_{t+H}, a_{t+H}, z_g)

    Args:
        predicted_rewards: r_{t+k} (Eq. 3 on predicted latents) for each block. Shape (B, N, H).
        terminal_q_values: min(Q₁, Q₂)(ẑ_{t+H}, a_{t+H}, z_g) for each candidate, with a_{t+H}
            `agent.sample_actions` at the plan's last h predicted latents, as TD-MPC2; the
            solver gets the values from `agent.action_values`. Shape (B, N).
        discount: γ, the per-block discount the critics were trained with.

    Returns:
        J for each candidate plan. Shape (B, N).
    """
    raise NotImplementedError
