"""What a trained agent adds to CEM: proposals and value scoring (docs/algorithms.md §3)."""

from __future__ import annotations

import torch
from stable_worldmodel.wm import lewm

from pgcem import world_model as world_model_lib
from pgcem.agents.base import agent as base_agent
from pgcem.environments.base import decision_state as base_decision_state
from pgcem.training import rewards as rewards_lib


def propose_policy_candidates(
    world_model: lewm.LeWM,
    agent: base_agent.Agent,
    decision_states: base_decision_state.DecisionState,
    num_policy_samples: int,
    horizon: int,
    context_size: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Candidate plans from rolling the agent through the world model (# PROPOSE).

    Drawn once per planning call and kept in every CEM iteration, as TD-MPC2 does: the solver
    calls this once per `solve`. The agent sees the full latent history z_{t−h+1:t}, then
    predicted latents; the predictor starts from the newest `context_size` latents, as the
    plans are scored (docs/algorithms.md, Decisions: world-model context).

    Args:
        world_model: The frozen LeWM.
        agent: Its `sample_actions` picks each block.
        decision_states: Where each environment's plan starts, with its goal z_g (batch B).
        num_policy_samples: N_π.
        horizon: H.
        context_size: Latents the predictor starts from (1 = upstream's planner).
        generator: Source of the agent's noise.

    Returns:
        Policy-proposed plans. Shape (B, N_π, H, A).
    """
    batch_size = decision_states.latent_history.shape[0]  # B
    max_context_size = world_model_lib.history_size(world_model)  # h
    agent_latent_history = decision_states.latent_history.repeat_interleave(
        num_policy_samples, dim=0
    )  # z_{t−h+1:t}, (B·N_π, h, D)
    goal_latents = decision_states.goal_latents.repeat_interleave(num_policy_samples, dim=0)
    action_history = decision_states.action_history.repeat_interleave(num_policy_samples, dim=0)
    context_latents = list(agent_latent_history[:, -context_size:].unbind(dim=1))
    context_actions = list(
        action_history[:, action_history.shape[1] - (context_size - 1) :].unbind(dim=1)
    )
    planned_actions = []
    for _ in range(horizon):
        actions = agent.sample_actions(  # a_{t+k} ~ π_φ (Eq. 4), (B·N_π, A)
            latent_history=agent_latent_history, goal_latents=goal_latents, generator=generator
        )
        planned_actions.append(actions)
        context_actions.append(actions)
        first = max(0, len(context_latents) - max_context_size)
        next_latents = world_model_lib.predict_next_latents(  # ẑ_{t+k+1}, (B·N_π, D)
            world_model=world_model,
            latent_history=torch.stack(context_latents[first:], dim=1),
            action_history=torch.stack(context_actions[first:], dim=1),
        )
        context_latents.append(next_latents)
        agent_latent_history = torch.cat(
            [agent_latent_history[:, 1:], next_latents.unsqueeze(1)], dim=1
        )
    policy_candidates = torch.stack(planned_actions, dim=1).reshape(
        batch_size, num_policy_samples, horizon, -1
    )  # (B, N_π, H, A)
    return policy_candidates


def candidate_rewards_and_terminal_values(
    world_model: lewm.LeWM,
    agent: base_agent.Agent,
    decision_states: base_decision_state.DecisionState,
    candidates: torch.Tensor,
    context_size: int,
    reward_kind: str,
    distance_scale: float | None,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The two inputs of J (Eq. 10) for every candidate: r_{t+k} and min(Q₁, Q₂) at the end.

    Rolls the candidates through the predictor from the newest `context_size` latents (as the
    baseline cost does), scores each block by the reward the agent trained with (Eq. 3 or 11),
    and asks the agent for
    min(Q₁, Q₂)(ẑ_{t+H}, a_{t+H}, z_g) with a_{t+H} a policy sample at the plan's last h
    latents (as TD-MPC2).

    Args:
        world_model: The frozen LeWM.
        agent: Supplies `sample_actions` and `action_values`.
        decision_states: Where each environment's plans start (batch B).
        candidates: a_{t:t+H−1} for each candidate. Shape (B, N, H, A).
        context_size: Latents the predictor starts from (1 = upstream's planner).
        reward_kind: The agent's reward, `progress` (Eq. 3) or `distance` (Eq. 11).
        distance_scale: s for Eq. 11; unused by Eq. 3.
        generator: Source of the agent's noise for a_{t+H}.

    Returns:
        r_{t+k}, shape (B, N, H), and min(Q₁, Q₂)(ẑ_{t+H}, a_{t+H}, z_g), shape (B, N).
    """
    batch_size, num_samples, horizon, _ = candidates.shape  # B, N, H, A
    history_size = decision_states.latent_history.shape[1]  # h
    planning_states = base_decision_state.DecisionState(
        latent_history=decision_states.latent_history[:, -context_size:],
        action_history=decision_states.action_history[
            :, decision_states.action_history.shape[1] - (context_size - 1) :
        ],
        goal_latents=decision_states.goal_latents,
    )
    predicted_latents = world_model_lib.rollout_latents(  # ẑ_{t+1:t+H}, (B, N, H, D)
        world_model=world_model, decision_states=planning_states, planned_actions=candidates
    )
    latent_dim = predicted_latents.shape[-1]  # D
    real_history = decision_states.latent_history.unsqueeze(1).expand(
        -1, num_samples, -1, -1
    )  # z_{t−h+1:t}, (B, N, h, D)
    latent_sequence = torch.cat([real_history, predicted_latents], dim=2)  # (B, N, h + H, D)
    goal_latents = decision_states.goal_latents[:, None, None, :]  # z_g, (B, 1, 1, D)
    predicted_rewards = rewards_lib.block_rewards(  # r_{t+k}, (B, N, H)
        latents=latent_sequence[:, :, history_size - 1 : -1],
        next_latents=latent_sequence[:, :, history_size:],
        goal_latents=goal_latents,
        reward_kind=reward_kind,
        distance_scale=distance_scale,
    )
    terminal_history = latent_sequence[:, :, -history_size:].reshape(
        batch_size * num_samples, history_size, latent_dim
    )  # ẑ_{t+H−h+1:t+H}, (B·N, h, D)
    flat_goal_latents = decision_states.goal_latents.repeat_interleave(num_samples, dim=0)
    terminal_actions = agent.sample_actions(  # a_{t+H}, (B·N, A)
        latent_history=terminal_history, goal_latents=flat_goal_latents, generator=generator
    )
    terminal_q_values = agent.action_values(  # min(Q₁, Q₂), (B, N)
        latent_history=terminal_history, actions=terminal_actions, goal_latents=flat_goal_latents
    ).reshape(batch_size, num_samples)
    return predicted_rewards, terminal_q_values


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
