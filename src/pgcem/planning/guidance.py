"""What a trained agent adds to CEM: proposals and value scoring (docs/algorithms.md §3)."""

from __future__ import annotations

import torch
from stable_worldmodel.wm import lewm

from pgcem.agents.base import agent as base_agent
from pgcem.environments.base import decision_state as base_decision_state
from pgcem.training import imagination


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
    batch_size = decision_states.goal_latents.shape[0]  # B

    def repeat_per_proposal(values: torch.Tensor) -> torch.Tensor:
        """(B, ...) → (B · N_π, ...), each environment's rows together."""
        repeated = values.repeat_interleave(num_policy_samples, dim=0)
        return repeated

    proposal_states = base_decision_state.DecisionState(
        latent_history=repeat_per_proposal(decision_states.latent_history),
        action_history=repeat_per_proposal(decision_states.action_history),
        goal_latents=repeat_per_proposal(decision_states.goal_latents),
    )  # B · N_π start states
    # The same rollout as training's imagination: a_t ~ π at each block, ẑ_{t+1} predicted.
    transitions = imagination.imagine_transitions(
        world_model=world_model,
        agent=agent,
        decision_states=proposal_states,
        num_steps=horizon,
        generator=generator,
    )  # rows k · B · N_π + i are block k
    proposed_plans = transitions.actions.reshape(horizon, batch_size, num_policy_samples, -1)
    proposed_plans = proposed_plans.permute(1, 2, 0, 3)  # (B, N_π, H, A)
    return proposed_plans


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
    horizon = predicted_rewards.shape[-1]  # H
    discounts = discount ** torch.arange(horizon, device=predicted_rewards.device)  # γ^k, (H,)
    discounted_returns = (discounts * predicted_rewards).sum(dim=-1)  # Σ γ^k r_{t+k}, (B, N)
    objective = discounted_returns + discount**horizon * terminal_q_values  # J, (B, N)
    return objective
