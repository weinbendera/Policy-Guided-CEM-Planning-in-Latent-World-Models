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
        B × num_steps transitions, flattened for the replay buffer, step-major (all starts' first
        block, then all second blocks, ...).
    """
    latent_history = decision_states.latent_history  # z_{t−h+1:t}, (B, h, D)
    action_history = decision_states.action_history  # a_{t−h+1:t−1}, (B, h − 1, A)
    goal_latents = decision_states.goal_latents  # z_g, (B, D)
    steps = []
    with torch.no_grad():
        for _ in range(num_steps):
            # IMAGINE
            actions = agent.sample_actions(  # a_t ~ π_φ (Eq. 4), (B, A)
                latent_history=latent_history, goal_latents=goal_latents, generator=generator
            )
            next_latents = world_model_lib.predict_next_latents(  # ẑ_{t+1}, (B, D)
                world_model=world_model,
                latent_history=latent_history,
                action_history=torch.cat([action_history, actions.unsqueeze(1)], dim=1),
            )
            rewards = rewards_lib.latent_progress_rewards(  # r_t (Eq. 3), (B,)
                latents=latent_history[:, -1], next_latents=next_latents, goal_latents=goal_latents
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
            latent_history = torch.cat([latent_history[:, 1:], next_latents.unsqueeze(1)], dim=1)
            action_history = torch.cat([action_history[:, 1:], actions.unsqueeze(1)], dim=1)
    transitions = replay_buffer.Transitions(
        latent_history=torch.cat([step.latent_history for step in steps]),
        actions=torch.cat([step.actions for step in steps]),
        rewards=torch.cat([step.rewards for step in steps]),
        next_latents=torch.cat([step.next_latents for step in steps]),
        goal_latents=torch.cat([step.goal_latents for step in steps]),
    )
    return transitions
