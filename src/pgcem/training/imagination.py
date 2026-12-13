"""Imagined rollouts: any agent acting inside the frozen world model (docs/algorithms.md §2)."""

from __future__ import annotations

import torch
from stable_worldmodel.wm import lewm

from pgcem import world_model as world_model_lib
from pgcem.agents.base import agent as base_agent
from pgcem.environments.base import decision_state as base_decision_state
from pgcem.training import replay_buffer
from pgcem.training import rewards as rewards_lib


def imagine_transitions(
    world_model: lewm.LeWM,
    agent: base_agent.Agent,
    decision_states: base_decision_state.DecisionState,
    num_steps: int,
    reward_kind: str,
    distance_scale: float | None,
    generator: torch.Generator,
) -> replay_buffer.Transitions:
    """Roll the policy forward through the world model and score each step (Eqs. 3 or 11, 4).

    For each of `num_steps` blocks: a_t from `agent.sample_actions`, ẑ_{t+1} from the predictor,
    r_t by the agent's reward (Eq. 3 or Eq. 11).
    Runs without gradients. Imagined episodes run a fixed `num_steps` blocks (10 on Push-T) and
    never terminate: near the goal the progress reward is about 0.

    The agent sees the last h latents. The predictor's window starts from the decision state's
    h latents and grows with predicted ones up to its own context (`world_model.history_size`),
    as `LeWM.rollout` (and so `world_model.rollout_latents`) does when planning. At h equal to
    that context the two windows coincide.

    Args:
        world_model: The frozen LeWM.
        agent: The agent acting.
        decision_states: The start states with their hindsight goals z_g (batch B).
        num_steps: Action blocks to imagine per start state.
        reward_kind: `progress` (Eq. 3) or `distance` (Eq. 11).
        distance_scale: s for Eq. 11; unused by Eq. 3.
        generator: Source of the agent's noise.

    Returns:
        B × num_steps transitions, flattened for the replay buffer, step-major (all starts' first
        block, then all second blocks, ...).

    Raises:
        ValueError: If h is longer than the predictor's context.
    """
    history_size = decision_states.latent_history.shape[1]  # h
    max_context_size = world_model_lib.history_size(world_model)  # the predictor's context
    if history_size > max_context_size:
        raise ValueError(f"h = {history_size} exceeds the predictor's {max_context_size} latents.")
    goal_latents = decision_states.goal_latents  # z_g, (B, D)
    context_latents = decision_states.latent_history  # the predictor's window, (B, ≤ 3, D)
    context_actions = decision_states.action_history  # the blocks between them, (B, ≤ 2, A)
    steps = []
    with torch.no_grad():
        for _ in range(num_steps):
            # IMAGINE
            latent_history = context_latents[:, -history_size:]  # z_{t−h+1:t}, (B, h, D)
            actions = agent.sample_actions(  # a_t ~ π_φ (Eq. 4), (B, A)
                latent_history=latent_history, goal_latents=goal_latents, generator=generator
            )
            context_actions = torch.cat([context_actions, actions.unsqueeze(1)], dim=1)
            next_latents = world_model_lib.predict_next_latents(  # ẑ_{t+1}, (B, D)
                world_model=world_model,
                latent_history=context_latents,
                action_history=context_actions,
            )
            rewards = rewards_lib.block_rewards(  # r_t (Eq. 3 or 11), (B,)
                latents=latent_history[:, -1],
                next_latents=next_latents,
                goal_latents=goal_latents,
                reward_kind=reward_kind,
                distance_scale=distance_scale,
            )
            steps.append(
                replay_buffer.Transitions(
                    latent_history=latent_history,
                    actions=actions,
                    rewards=rewards,
                    next_latents=next_latents,
                    goal_latents=goal_latents,
                )
            )
            # slide the predictor's window: one action block fewer than latents
            context_latents = torch.cat([context_latents, next_latents.unsqueeze(1)], dim=1)
            context_latents = context_latents[:, -max_context_size:]
            num_context_actions = context_latents.shape[1] - 1
            context_actions = context_actions[:, context_actions.shape[1] - num_context_actions :]
    transitions = replay_buffer.Transitions(
        latent_history=torch.cat([step.latent_history for step in steps]),
        actions=torch.cat([step.actions for step in steps]),
        rewards=torch.cat([step.rewards for step in steps]),
        next_latents=torch.cat([step.next_latents for step in steps]),
        goal_latents=torch.cat([step.goal_latents for step in steps]),
    )
    return transitions
