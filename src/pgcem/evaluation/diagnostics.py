"""Planner diagnostic: what LeWM predicts for a plan, how each score ranks it, what really happens.

Not part of the method and not a reported result; the findings are in `docs/handoff.md` ("Why
the agent-based methods lose"). For held-out start/goal pairs it collects H-block plans from
several sources, then for every plan compares LeWM's prediction ẑ_{t+1:t+H}, the planning scores
(C by Eq. 1, J by Eq. 10 with each agent) and the real outcome: the plan executed open loop in the
simulator, the frame after each block encoded to z_{t+1:t+H}, and the environment's success test.

Plan sets, each z-scored with shape (B, n, H, A):

    expert                      the dataset's next H blocks
    gaussian                    CEM's first-iteration distribution, N(0, σ₀²)
    proposals_<agent>           π_φ rolled through the world model (# PROPOSE)
    cem_baseline_plan / _final  μ after CEM scored by C, and that run's last candidates
    cem_critic_<agent>_plan     μ after CEM scored by J (one agent also keeps `_final`)
    cem_proposals_<agent>_plan  μ after CEM with N_π proposals, scored by C
    sac_alone_<agent>           the agent's deterministic action, closed loop on real frames

The CEM runs follow `GuidedCEMSolver.solve` (# SAMPLE, # EVALUATE, # SELECT, # REFIT) on decision
states built directly from the dataset, as at an evaluation episode's first decision.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import multiprocessing
import multiprocessing.pool
import pathlib
from collections.abc import Callable

import numpy as np
import stable_worldmodel as swm
import torch
from scipy import stats
from sklearn import preprocessing
from stable_worldmodel.wm import lewm
from torchvision import tv_tensors

from pgcem import data
from pgcem import world_model as world_model_lib
from pgcem.agents.base import agent as base_agent
from pgcem.environments.base import decision_state as base_decision_state
from pgcem.environments.base import env as base_env
from pgcem.planning import cem as cem_lib
from pgcem.planning import guidance
from pgcem.training import rewards as rewards_lib

_logger = logging.getLogger(__name__)


@dataclasses.dataclass
class DiagnosedAgent:
    """A trained agent and the discount its critic was trained with.

    Attributes:
        name: Label used in plan-set and record names, e.g. `q99`.
        agent: The agent.
        discount: γ, for J (Eq. 10).
        reward_kind: The reward it trained with, `progress` (Eq. 3) or `distance` (Eq. 11).
        distance_scale: s for Eq. 11; None for Eq. 3.
    """

    name: str
    agent: base_agent.Agent
    discount: float  # γ
    reward_kind: str
    distance_scale: float | None  # s


def to_primitive_actions(
    plans: np.ndarray, action_normalizer: preprocessing.StandardScaler, primitive_dim: int
) -> np.ndarray:
    """z-scored action blocks to the environment's actions, as `WorldModelPolicy` does.

    Args:
        plans: z-scored plans. Shape (..., H, A).
        action_normalizer: The `action` normalizer from `data.fit_normalizers`.
        primitive_dim: Dimension of one environment action.

    Returns:
        Environment actions. Shape (..., H · A / primitive_dim, primitive_dim).
    """
    num_steps = plans.shape[-2] * plans.shape[-1] // primitive_dim
    primitive_actions = action_normalizer.inverse_transform(
        plans.reshape(-1, primitive_dim)
    ).reshape(*plans.shape[:-2], num_steps, primitive_dim)
    return primitive_actions


def encode_frames(
    world_model: lewm.LeWM,
    frames: np.ndarray,
    transform: Callable[[torch.Tensor], torch.Tensor],
    device: str,
    batch_size: int,
) -> torch.Tensor:
    """Encode rendered frames as the planner encodes its observations.

    Args:
        world_model: The frozen LeWM.
        frames: Rendered frames, uint8. Shape (M, H, W, 3).
        transform: The image transform from `data.image_transform`.
        device: Where to encode.
        batch_size: Frames per forward pass.

    Returns:
        z for each frame. Shape (M, D).
    """
    latents = []
    for first in range(0, len(frames), batch_size):
        pixels = torch.from_numpy(np.ascontiguousarray(frames[first : first + batch_size]))
        pixels = transform(tv_tensors.Image(pixels.permute(0, 3, 1, 2))).as_subclass(torch.Tensor)
        batch_latents = world_model_lib.encode_observations(
            world_model=world_model, pixels=pixels.to(device)[:, None]
        )[:, 0]  # z, (b, D)
        latents.append(batch_latents.float())
    frame_latents = torch.cat(latents)  # z, (M, D)
    return frame_latents


def simulate(
    environment: base_env.Environment,
    pool: multiprocessing.pool.Pool,
    start_states: np.ndarray,
    goal_states: np.ndarray,
    primitive_actions: np.ndarray,
    frame_interval: int,
    image_size: int,
    plans_per_job: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute every start's plans in the simulator, split across the pool's workers.

    Args:
        environment: The task.
        pool: Worker processes for `environment.simulate_plans`.
        start_states: Each start. Shape (B, state_dim).
        goal_states: Each goal. Shape (B, state_dim).
        primitive_actions: Each start's plans, in environment units. Shape (B, P, T, prim).
        frame_interval: Steps between rendered frames.
        image_size: Frame side in pixels.
        plans_per_job: Plans one worker executes per job.

    Returns:
        Frames, shape (B, P, 1 + T // frame_interval, image_size, image_size, 3), uint8; and
        final states, shape (B, P, state_dim).
    """
    num_starts, num_plans = primitive_actions.shape[:2]
    jobs = [
        (
            start_states[i],
            goal_states[i],
            primitive_actions[i, first : first + plans_per_job],
            frame_interval,
            image_size,
        )
        for i in range(num_starts)
        for first in range(0, num_plans, plans_per_job)
    ]
    results = pool.starmap(environment.simulate_plans, jobs)
    frames = np.concatenate([plan_frames for plan_frames, _ in results]).reshape(
        num_starts, num_plans, *results[0][0].shape[1:]
    )  # (B, P, 1 + T // frame_interval, H, W, 3)
    final_states = np.concatenate([states for _, states in results]).reshape(
        num_starts, num_plans, -1
    )  # (B, P, state_dim)
    return frames, final_states


def predict_latents(
    world_model: lewm.LeWM,
    planning_states: base_decision_state.DecisionState,
    plans: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """ẑ_{t+1:t+H} for every plan, as the planner predicts them.

    Args:
        world_model: The frozen LeWM.
        planning_states: The predictor's context (the newest latent, as upstream's planner).
        plans: a_{t:t+H−1}. Shape (B, n, H, A).
        chunk_size: Plans per predictor call.

    Returns:
        ẑ_{t+1:t+H}. Shape (B, n, H, D).
    """
    chunks = [
        world_model_lib.rollout_latents(
            world_model=world_model,
            decision_states=planning_states,
            planned_actions=plans[:, first : first + chunk_size],
        )
        for first in range(0, plans.shape[1], chunk_size)
    ]
    predicted_latents = torch.cat(chunks, dim=1)  # ẑ_{t+1:t+H}, (B, n, H, D)
    return predicted_latents


def objective_parts(
    world_model: lewm.LeWM,
    diagnosed_agent: DiagnosedAgent,
    decision_states: base_decision_state.DecisionState,
    plans: torch.Tensor,
    context_size: int,
    generator: torch.Generator,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """J (Eq. 10) and its two terms for every plan.

    Args:
        world_model: The frozen LeWM.
        diagnosed_agent: The agent and its γ.
        decision_states: The full decision states (the agent sees the latent history).
        plans: a_{t:t+H−1}. Shape (B, n, H, A).
        context_size: Latents the predictor starts from (1 = upstream's planner).
        generator: Source of the agent's noise for a_{t+H}.
        chunk_size: Plans per call.

    Returns:
        Σ_k γ^k r_{t+k}, γ^H min(Q₁, Q₂) and J. Each of shape (B, n).
    """
    predicted_rewards, terminal_q_values = [], []
    for first in range(0, plans.shape[1], chunk_size):
        chunk_rewards, chunk_q_values = guidance.candidate_rewards_and_terminal_values(
            world_model=world_model,
            agent=diagnosed_agent.agent,
            decision_states=decision_states,
            candidates=plans[:, first : first + chunk_size],
            context_size=context_size,
            reward_kind=diagnosed_agent.reward_kind,
            distance_scale=diagnosed_agent.distance_scale,
            generator=generator,
        )
        predicted_rewards.append(chunk_rewards)
        terminal_q_values.append(chunk_q_values)
    predicted_rewards = torch.cat(predicted_rewards, dim=1)  # r_{t+k}, (B, n, H)
    terminal_q_values = torch.cat(terminal_q_values, dim=1)  # min(Q₁, Q₂), (B, n)
    discount = diagnosed_agent.discount  # γ
    horizon = predicted_rewards.shape[-1]  # H
    objectives = guidance.planning_objective(
        predicted_rewards=predicted_rewards, terminal_q_values=terminal_q_values, discount=discount
    )  # J, (B, n)
    discounts = discount ** torch.arange(horizon, device=predicted_rewards.device)  # γ^k
    reward_sums = (discounts * predicted_rewards).sum(dim=-1)  # Σ γ^k r_{t+k}, (B, n)
    terminal_values = discount**horizon * terminal_q_values  # γ^H min(Q₁, Q₂), (B, n)
    return reward_sums, terminal_values, objectives


def run_cem(
    score: Callable[[torch.Tensor], torch.Tensor],
    maximize: bool,
    batch_size: int,
    horizon: int,
    action_dim: int,
    num_samples: int,
    num_elites: int,
    num_iterations: int,
    initial_action_std: float,
    generator: torch.Generator,
    device: str,
    policy_candidates: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CEM from μ = 0, σ = σ₀, as `GuidedCEMSolver.solve` without a warm start.

    Args:
        score: C or J for candidates of shape (B, N, H, A), returning (B, N).
        maximize: Keep the highest scores (J) instead of the lowest (C).
        batch_size: B, starts planned together.
        horizon: H.
        action_dim: A.
        num_samples: N, Gaussian plus policy candidates.
        num_elites: K.
        num_iterations: I.
        initial_action_std: σ₀.
        generator: Source of the Gaussian samples.
        device: Where to plan.
        policy_candidates: N_π policy proposals kept in every iteration, or None.
            Shape (B, N_π, H, A).

    Returns:
        The returned plan μ, shape (B, H, A), and the last iteration's candidates, shape
        (B, N, H, A).
    """
    action_mean = torch.zeros(batch_size, horizon, action_dim, device=device)  # μ, (B, H, A)
    action_std = initial_action_std * torch.ones_like(action_mean)  # σ, (B, H, A)
    num_policy_samples = 0 if policy_candidates is None else policy_candidates.shape[1]  # N_π
    candidates = action_mean[:, None]
    for _ in range(num_iterations):
        # SAMPLE
        candidates = cem_lib.sample_gaussian_candidates(
            action_mean=action_mean,
            action_std=action_std,
            num_samples=num_samples - num_policy_samples,
            generator=generator,
        )
        if policy_candidates is not None:
            candidates = torch.cat([candidates, policy_candidates], dim=1)  # (B, N, H, A)
        # EVALUATE
        scores = score(candidates)  # C or J, (B, N)
        # SELECT
        elites = cem_lib.select_elites(
            candidates=candidates, scores=scores, num_elites=num_elites, maximize=maximize
        )
        # REFIT
        action_mean, action_std = cem_lib.refit_action_distribution(elites)
    return action_mean, candidates


def first_decision_states(
    start_latents: torch.Tensor, goal_latents: torch.Tensor, history_size: int, action_dim: int
) -> base_decision_state.DecisionState:
    """Decision states at an evaluation episode's first decision.

    Before the episode's start the first frame is repeated with zero (z-scored mean) action
    blocks (docs/algorithms.md §3, world-model context).

    Args:
        start_latents: z_t, the encoded start frames. Shape (B, D).
        goal_latents: z_g. Shape (B, D).
        history_size: h.
        action_dim: A.

    Returns:
        The decision states.
    """
    decision_states = base_decision_state.DecisionState(
        latent_history=start_latents[:, None].repeat(1, history_size, 1),
        action_history=torch.zeros(
            len(start_latents), history_size - 1, action_dim, device=start_latents.device
        ),
        goal_latents=goal_latents,
    )
    return decision_states


def run_diagnostic(
    world_model: lewm.LeWM,
    environment: base_env.Environment,
    diagnosed_agents: list[DiagnosedAgent],
    critic_final_agent: str,
    dataset: swm.data.HDF5Dataset,
    action_normalizer: preprocessing.StandardScaler,
    start_rows: np.ndarray,
    goal_offset_steps: int,
    history_size: int,
    image_size: int,
    horizon: int,
    action_block: int,
    num_samples: int,
    num_elites: int,
    num_iterations: int,
    initial_action_std: float,
    num_policy_samples: int,
    context_size: int,
    num_gaussian_plans: int,
    num_final_candidates: int,
    num_proposal_plans: int,
    chunk_size: int,
    plans_per_job: int,
    num_workers: int,
    terminal_weights: list[float],
    generator: torch.Generator,
    device: str,
    output_directory: pathlib.Path,
) -> dict:
    """Collect the plan sets, judge every plan, and write the records and their summary.

    Writes `plans.npz` (every record, per start and plan), `summary.json` and `report.txt`.

    Args:
        world_model: The frozen LeWM.
        environment: The task.
        diagnosed_agents: The trained agents to propose, score and act.
        critic_final_agent: Name of the agent whose critic-scored CEM also keeps its last
            candidates as a plan set.
        dataset: The offline dataset, with `action` and `state` cached.
        action_normalizer: The `action` normalizer from `data.fit_normalizers`.
        start_rows: Dataset row of each start. Shape (B,).
        goal_offset_steps: Steps from start to goal.
        history_size: h.
        image_size: The world model's input size.
        horizon: H.
        action_block: Env steps per block.
        num_samples: N.
        num_elites: K.
        num_iterations: I.
        initial_action_std: σ₀.
        num_policy_samples: N_π, proposals used by proposals-only CEM.
        context_size: Latents the predictor starts from (1 = upstream's planner).
        num_gaussian_plans: Plans in the `gaussian` set.
        num_final_candidates: Last-iteration candidates kept per CEM run that keeps them.
        num_proposal_plans: Plans in each `proposals_<agent>` set (≥ N_π).
        chunk_size: Plans per world-model call.
        plans_per_job: Plans per simulator job.
        num_workers: Simulator processes.
        terminal_weights: Weights on γ^H min(Q₁, Q₂) to test in the summary.
        generator: The run's torch generator.
        device: Where the models run.
        output_directory: This run's directory.

    Returns:
        The summary, as written to `summary.json`.
    """
    num_starts = len(start_rows)  # B
    primitive_dim = environment.primitive_action_dim
    action_dim = primitive_dim * action_block  # A
    num_steps = horizon * action_block  # T = H · block
    transform = data.image_transform(image_size)
    goal_rows = start_rows + goal_offset_steps
    state_column = dataset.get_col_data("state")
    start_states = np.asarray(state_column[start_rows], dtype=np.float64)  # (B, state_dim)
    goal_states = np.asarray(state_column[goal_rows], dtype=np.float64)
    action_rows = start_rows[:, None] + np.arange(num_steps)
    expert_actions = np.asarray(dataset.get_col_data("action")[action_rows], dtype=np.float64)

    with multiprocessing.get_context("spawn").Pool(num_workers) as pool, torch.inference_mode():

        def run_simulator(
            starts: np.ndarray, goals: np.ndarray, actions: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            outputs = simulate(
                environment=environment,
                pool=pool,
                start_states=starts,
                goal_states=goals,
                primitive_actions=actions,
                frame_interval=action_block,
                image_size=image_size,
                plans_per_job=plans_per_job,
            )
            return outputs

        def encode(frames: np.ndarray) -> torch.Tensor:
            latents = encode_frames(
                world_model=world_model,
                frames=frames,
                transform=transform,
                device=device,
                batch_size=256,
            )
            return latents

        # latents of the start and goal: dataset frames (as the evaluation's goal) and renders
        dataset_pixels = data.load_pixels(
            dataset=dataset,
            rows=np.concatenate([start_rows, goal_rows]),
            history_size=1,
            action_block=action_block,
            transform=transform,
        ).to(device)  # (2B, 1, 3, 224, 224)
        dataset_latents = world_model_lib.encode_observations(
            world_model=world_model, pixels=dataset_pixels
        )[:, 0].float()
        start_latents, goal_latents = dataset_latents[:num_starts], dataset_latents[num_starts:]
        no_actions = np.zeros((num_starts, 1, 0, primitive_dim))
        start_renders, _ = run_simulator(start_states, goal_states, no_actions)
        goal_renders, _ = run_simulator(goal_states, goal_states, no_actions)
        start_latents_render = encode(start_renders[:, 0, 0])  # z_t of the rendered start
        goal_latents_render = encode(goal_renders[:, 0, 0])

        decision_states = first_decision_states(
            start_latents=start_latents_render,
            goal_latents=goal_latents,
            history_size=history_size,
            action_dim=action_dim,
        )
        planning_states = base_decision_state.DecisionState(
            latent_history=decision_states.latent_history[:, -context_size:],
            action_history=decision_states.action_history[
                :, decision_states.action_history.shape[1] - (context_size - 1) :
            ],
            goal_latents=goal_latents,
        )

        def costs(plans: torch.Tensor) -> torch.Tensor:  # C (Eq. 1), (B, n)
            predicted_final_latents = predict_latents(
                world_model=world_model,
                planning_states=planning_states,
                plans=plans,
                chunk_size=chunk_size,
            )[:, :, -1]
            plan_costs = rewards_lib.latent_distance(
                latents=predicted_final_latents, goal_latents=goal_latents[:, None]
            )
            return plan_costs

        def keep_some(candidates: torch.Tensor) -> torch.Tensor:
            kept = torch.randperm(candidates.shape[1], device=device, generator=generator)
            kept_candidates = candidates[:, kept[:num_final_candidates]]
            return kept_candidates

        cem_settings = dict(
            batch_size=num_starts,
            horizon=horizon,
            action_dim=action_dim,
            num_samples=num_samples,
            num_elites=num_elites,
            num_iterations=num_iterations,
            initial_action_std=initial_action_std,
            generator=generator,
            device=device,
        )

        # the plan sets, in a fixed order (the generator's draws follow it)
        plan_sets: dict[str, torch.Tensor] = {}
        expert_plans = expert_actions.reshape(num_starts, num_steps * primitive_dim)
        expert_plans = action_normalizer.transform(expert_plans.reshape(-1, primitive_dim)).reshape(
            num_starts, 1, horizon, action_dim
        )
        plan_sets["expert"] = torch.tensor(expert_plans, dtype=torch.float32, device=device)
        plan_sets["gaussian"] = initial_action_std * torch.randn(
            num_starts,
            num_gaussian_plans,
            horizon,
            action_dim,
            device=device,
            generator=generator,
        )
        proposals = {}
        for diagnosed in diagnosed_agents:
            proposals[diagnosed.name] = guidance.propose_policy_candidates(
                world_model=world_model,
                agent=diagnosed.agent,
                decision_states=decision_states,
                num_policy_samples=num_proposal_plans,
                horizon=horizon,
                context_size=context_size,
                generator=generator,
            )  # (B, n, H, A)
            plan_sets[f"proposals_{diagnosed.name}"] = proposals[diagnosed.name]
        plan, final_candidates = run_cem(score=costs, maximize=False, **cem_settings)
        plan_sets["cem_baseline_plan"] = plan[:, None]
        plan_sets["cem_baseline_final"] = keep_some(final_candidates)
        _logger.info("baseline CEM done")
        for diagnosed in diagnosed_agents:

            def objectives(
                plans: torch.Tensor, diagnosed: DiagnosedAgent = diagnosed
            ) -> torch.Tensor:
                plan_objectives = objective_parts(
                    world_model=world_model,
                    diagnosed_agent=diagnosed,
                    decision_states=decision_states,
                    plans=plans,
                    context_size=context_size,
                    generator=generator,
                    chunk_size=chunk_size,
                )[2]  # J, (B, n)
                return plan_objectives

            plan, final_candidates = run_cem(score=objectives, maximize=True, **cem_settings)
            plan_sets[f"cem_critic_{diagnosed.name}_plan"] = plan[:, None]
            if diagnosed.name == critic_final_agent:
                plan_sets[f"cem_critic_{diagnosed.name}_final"] = keep_some(final_candidates)
            plan, _ = run_cem(
                score=costs,
                maximize=False,
                policy_candidates=proposals[diagnosed.name][:, :num_policy_samples],
                **cem_settings,
            )
            plan_sets[f"cem_proposals_{diagnosed.name}_plan"] = plan[:, None]
            _logger.info("%s: critic-scored and proposals CEM done", diagnosed.name)

        # each agent alone, closed loop: act on the real frame after every block
        for diagnosed in diagnosed_agents:
            latent_history = decision_states.latent_history.clone()  # z_{t−h+1:t}, (B, h, D)
            executed_blocks = torch.zeros(num_starts, horizon, action_dim, device=device)
            for block in range(horizon):
                executed_blocks[:, block] = diagnosed.agent.act(
                    latent_history=latent_history, goal_latents=goal_latents
                )  # a_t = c · tanh(μ_φ), (B, A)
                prefix = to_primitive_actions(
                    plans=executed_blocks[:, None, : block + 1].cpu().numpy(),
                    action_normalizer=action_normalizer,
                    primitive_dim=primitive_dim,
                )  # (B, 1, (block + 1) · action_block, prim)
                frames, _ = run_simulator(start_states, goal_states, prefix)
                new_latents = encode(frames[:, 0, -1])  # z after this block, (B, D)
                latent_history = torch.cat([latent_history[:, 1:], new_latents[:, None]], dim=1)
            plan_sets[f"sac_alone_{diagnosed.name}"] = executed_blocks[:, None]
        _logger.info("agents alone done")

        # judge every plan
        set_names = list(plan_sets)
        all_plans = torch.cat([plan_sets[name] for name in set_names], dim=1)  # (B, M, H, A)
        set_labels = np.concatenate(
            [np.full(plan_sets[name].shape[1], index) for index, name in enumerate(set_names)]
        )  # (M,)
        predicted_latents = predict_latents(
            world_model=world_model,
            planning_states=planning_states,
            plans=all_plans,
            chunk_size=chunk_size,
        )  # ẑ_{t+1:t+H}, (B, M, H, D)
        records = {
            "predicted_costs": rewards_lib.latent_distance(
                latents=predicted_latents[:, :, -1], goal_latents=goal_latents[:, None]
            )
            .cpu()
            .numpy(),  # C, (B, M)
            "predicted_norms": predicted_latents.norm(dim=-1).cpu().numpy(),  # |ẑ|, (B, M, H)
        }
        for diagnosed in diagnosed_agents:
            reward_sums, terminal_values, plan_objectives = objective_parts(
                world_model=world_model,
                diagnosed_agent=diagnosed,
                decision_states=decision_states,
                plans=all_plans,
                context_size=context_size,
                generator=generator,
                chunk_size=chunk_size,
            )
            records[f"reward_sums_{diagnosed.name}"] = reward_sums.cpu().numpy()
            records[f"terminal_values_{diagnosed.name}"] = terminal_values.cpu().numpy()
            records[f"objectives_{diagnosed.name}"] = plan_objectives.cpu().numpy()
        all_plans_np = all_plans.cpu().numpy()
        primitive_plans = to_primitive_actions(
            plans=all_plans_np, action_normalizer=action_normalizer, primitive_dim=primitive_dim
        )  # (B, M, T, prim)
        num_plans = all_plans.shape[1]  # M
        prediction_errors = np.zeros((num_starts, num_plans, horizon), dtype=np.float32)
        real_norms = np.zeros_like(prediction_errors)
        real_costs = np.zeros((num_starts, num_plans), dtype=np.float32)
        successes = np.zeros((num_starts, num_plans), dtype=bool)
        goal_errors = np.zeros((num_starts, num_plans), dtype=np.float32)
        for start in range(num_starts):
            frames, final_states = run_simulator(
                start_states[start : start + 1],
                goal_states[start : start + 1],
                primitive_plans[start : start + 1],
            )
            real_latents = encode(frames[0, :, 1:].reshape(-1, *frames.shape[-3:])).reshape(
                num_plans, horizon, -1
            )  # z_{t+1:t+H}, (M, H, D)
            prediction_errors[start] = (
                (predicted_latents[start] - real_latents).square().sum(dim=-1).cpu().numpy()
            )
            real_norms[start] = real_latents.norm(dim=-1).cpu().numpy()
            real_costs[start] = (
                rewards_lib.latent_distance(
                    latents=real_latents[:, -1], goal_latents=goal_latents[start]
                )
                .cpu()
                .numpy()
            )
            final_state_objects = environment.state_class.from_array(final_states[0])
            goal_repeated = environment.state_class.from_array(
                np.repeat(goal_states[start : start + 1], num_plans, axis=0)
            )
            successes[start] = final_state_objects.is_success(goal_repeated)
            goal_errors[start] = final_state_objects.goal_errors(goal_repeated)
            if start % 10 == 0:
                _logger.info("judged the plans of start %d of %d", start, num_starts)
        records.update(
            prediction_errors=prediction_errors,  # ‖ẑ − z‖², (B, M, H)
            real_norms=real_norms,  # |z|, (B, M, H)
            real_costs=real_costs,  # d(z_{t+H}, z_g), (B, M)
            successes=successes,
            goal_errors=goal_errors,
            action_abs_max=np.abs(all_plans_np).max(axis=(2, 3)),  # max |a| (z-scored), (B, M)
        )
        render_gaps = {
            "start": rewards_lib.latent_distance(
                latents=start_latents, goal_latents=start_latents_render
            )
            .cpu()
            .numpy(),
            "goal": rewards_lib.latent_distance(
                latents=goal_latents, goal_latents=goal_latents_render
            )
            .cpu()
            .numpy(),
        }
        start_goal_distances = (
            rewards_lib.latent_distance(latents=start_latents, goal_latents=goal_latents)
            .cpu()
            .numpy()
        )  # d(z_t, z_g), (B,)

    np.savez_compressed(
        output_directory / "plans.npz",
        set_names=np.array(set_names),
        set_labels=set_labels,
        start_rows=start_rows,
        start_states=start_states,
        goal_states=goal_states,
        start_goal_distances=start_goal_distances,
        render_gap_start=render_gaps["start"],
        render_gap_goal=render_gaps["goal"],
        **records,
    )
    summary = summarize(
        records=records,
        set_names=set_names,
        set_labels=set_labels,
        agent_names=[diagnosed.name for diagnosed in diagnosed_agents],
        discounts={diagnosed.name: diagnosed.discount for diagnosed in diagnosed_agents},
        reward_kinds={diagnosed.name: diagnosed.reward_kind for diagnosed in diagnosed_agents},
        horizon=horizon,
        terminal_weights=terminal_weights,
        start_goal_distances=start_goal_distances,
        render_gaps=render_gaps,
        goal_offset_steps=goal_offset_steps,
    )
    (output_directory / "summary.json").write_text(json.dumps(summary, indent=2))
    (output_directory / "report.txt").write_text(format_report(summary))
    return summary


def _mean_spearman(scores: np.ndarray, outcomes: np.ndarray, mask: np.ndarray) -> list[float]:
    """Mean ± standard error over starts of Spearman(score, outcome) within a start's plans.

    Args:
        scores: Higher is better. Shape (B, M).
        outcomes: Higher is better. Shape (B, M).
        mask: Plans to include. Shape (M,), bool.

    Returns:
        [mean, standard error]; starts with a constant score or outcome are skipped.
    """
    correlations = [
        stats.spearmanr(scores[i, mask], outcomes[i, mask]).statistic
        for i in range(scores.shape[0])
        if np.std(scores[i, mask]) > 0 and np.std(outcomes[i, mask]) > 0
    ]
    if not correlations:
        return [float("nan"), float("nan")]
    mean_and_error = [
        float(np.mean(correlations)),
        float(np.std(correlations) / np.sqrt(len(correlations))),
    ]
    return mean_and_error


def summarize(
    records: dict[str, np.ndarray],
    set_names: list[str],
    set_labels: np.ndarray,
    agent_names: list[str],
    discounts: dict[str, float],
    reward_kinds: dict[str, str],
    horizon: int,
    terminal_weights: list[float],
    start_goal_distances: np.ndarray,
    render_gaps: dict[str, np.ndarray],
    goal_offset_steps: int,
) -> dict:
    """The numbers in `docs/handoff.md`: per plan source, per score, and for the critic.

    The ranking pool is every set of many plans (expert, gaussian, proposals, final
    candidates); "late" is the baseline CEM's final candidates alone.

    Args:
        records: Per-plan records from `run_diagnostic`, each shaped (B, M[, H]).
        set_names: Plan-set names, in label order.
        set_labels: Each plan's set. Shape (M,).
        agent_names: The diagnosed agents.
        discounts: γ of each agent.
        reward_kinds: Each agent's reward, `progress` (Eq. 3) or `distance` (Eq. 11).
        horizon: H.
        terminal_weights: Weights λ for the score Σ γ^k r + λ γ^H min(Q₁, Q₂).
        start_goal_distances: d(z_t, z_g). Shape (B,).
        render_gaps: Squared latent gap between dataset and rendered start / goal frames.
        goal_offset_steps: Steps from start to goal.

    Returns:
        The summary (JSON-serializable).
    """
    num_starts = records["predicted_costs"].shape[0]  # B
    set_index = {name: index for index, name in enumerate(set_names)}
    is_pool = np.isin(
        set_labels,
        [
            index
            for name, index in set_index.items()
            if name in ("expert", "gaussian")
            or name.startswith("proposals_")
            or name.endswith("_final")
        ],
    )
    is_late = set_labels == set_index["cem_baseline_final"]
    real_outcomes = -records["real_costs"]  # higher is better
    task_outcomes = -records["goal_errors"]
    optimism_gaps = records["predicted_costs"] - records["real_costs"]

    by_source = {}
    for name, index in set_index.items():
        in_set = set_labels == index
        by_source[name] = {
            "num_plans": int(in_set.sum()),
            "median_action_abs_max": float(np.median(records["action_abs_max"][:, in_set])),
            "median_prediction_error_first_block": float(
                np.median(records["prediction_errors"][:, in_set, 0])
            ),
            "median_prediction_error_last_block": float(
                np.median(records["prediction_errors"][:, in_set, -1])
            ),
            "median_predicted_norm": float(np.median(records["predicted_norms"][:, in_set, -1])),
            "median_real_norm": float(np.median(records["real_norms"][:, in_set, -1])),
            "median_predicted_cost": float(np.median(records["predicted_costs"][:, in_set])),
            "median_real_cost": float(np.median(records["real_costs"][:, in_set])),
            "median_optimism_gap": float(np.median(optimism_gaps[:, in_set])),
            "median_goal_error": float(np.median(records["goal_errors"][:, in_set])),
            "success_rate": float(records["successes"][:, in_set].mean()),
        }

    scores = {"-C (baseline)": -records["predicted_costs"]}
    for name in agent_names:
        scores[f"J {name}"] = records[f"objectives_{name}"]
        scores[f"reward sum {name}"] = records[f"reward_sums_{name}"]
        scores[f"terminal value {name}"] = records[f"terminal_values_{name}"]
        for weight in terminal_weights:
            scores[f"rewards + {weight} terminal {name}"] = (
                records[f"reward_sums_{name}"] + weight * records[f"terminal_values_{name}"]
            )
    scores["oracle: -real C"] = real_outcomes
    rows = np.arange(num_starts)
    by_score = {}
    for score_name, score in scores.items():
        picked = np.where(is_pool[None], score, -np.inf).argmax(axis=1)  # (B,)
        by_score[score_name] = {
            "spearman_real_cost_pool": _mean_spearman(score, real_outcomes, is_pool),
            "spearman_goal_error_pool": _mean_spearman(score, task_outcomes, is_pool),
            "spearman_goal_error_late": _mean_spearman(score, task_outcomes, is_late),
            "picked_success_rate": float(records["successes"][rows, picked].mean()),
            "picked_median_goal_error": float(np.median(records["goal_errors"][rows, picked])),
            "picked_median_real_cost": float(np.median(records["real_costs"][rows, picked])),
        }
    best_success_in_pool = float(np.where(is_pool[None], records["successes"], 0).max(1).mean())

    critic = {}
    for name in agent_names:
        discount_to_horizon = discounts[name] ** horizon  # γ^H
        slopes, determinations = [], []
        for i in range(num_starts):
            distances = records["predicted_costs"][i, is_pool]
            terminal_q_values = records[f"terminal_values_{name}"][i, is_pool] / discount_to_horizon
            if np.std(distances) > 0:
                fit = stats.linregress(distances, terminal_q_values)
                slopes.append(fit.slope)
                determinations.append(fit.rvalue**2)
        slope = float(np.median(slopes))
        # With Eq. 3, J = d(z_t, z_g) − d(ẑ_H, z_g) + γ^H Q, so J weighs the end distance by
        # 1 − γ^H·slope (the baseline's −C weighs it by 1). Eq. 11 has no such closed form.
        if reward_kinds[name] == "progress":
            effective_weight = 1 - discount_to_horizon * slope
        else:
            effective_weight = float("nan")
        critic[name] = {
            "median_slope_q_vs_end_distance": slope,
            "median_r_squared": float(np.median(determinations)),
            "effective_weight_on_end_distance": effective_weight,
        }

    real_costs_pool = records["real_costs"][:, is_pool].ravel()
    successes_pool = records["successes"][:, is_pool].ravel()
    edges = np.quantile(real_costs_pool, [0, 0.1, 0.25, 0.5, 0.75, 1])
    success_by_real_cost = [
        {
            "low": float(low),
            "high": float(high),
            "success_rate": float(
                successes_pool[(real_costs_pool >= low) & (real_costs_pool <= high)].mean()
            ),
        }
        for low, high in zip(edges[:-1], edges[1:], strict=True)
    ]
    summary = {
        "goal_offset_steps": goal_offset_steps,
        "num_starts": num_starts,
        "median_start_goal_distance": float(np.median(start_goal_distances)),
        "median_render_gap": {key: float(np.median(gap)) for key, gap in render_gaps.items()},
        "by_source": by_source,
        "by_score": by_score,
        "best_success_rate_in_pool": best_success_in_pool,
        "critic": critic,
        "latent_cost_vs_task": {
            "spearman_real_cost_goal_error_pool": _mean_spearman(
                real_outcomes, task_outcomes, is_pool
            ),
            "success_by_real_cost": success_by_real_cost,
        },
    }
    return summary


def format_report(summary: dict) -> str:
    """The summary as readable tables.

    Args:
        summary: From `summarize`.

    Returns:
        The report text.
    """
    lines = [
        f"goal offset {summary['goal_offset_steps']} steps, {summary['num_starts']} starts;"
        f" median d(z_t, z_g) {summary['median_start_goal_distance']:.1f};"
        f" render gap start {summary['median_render_gap']['start']:.2f},"
        f" goal {summary['median_render_gap']['goal']:.2f}",
        "",
        "1. By plan source (medians over starts and plans; success = mean; one open-loop plan)",
        f"{'source':28s} {'n':>4s} {'|a|max':>7s} {'err b1':>7s} {'err bH':>7s} {'|ẑ_H|':>6s}"
        f" {'|z_H|':>6s} {'pred C':>7s} {'real C':>7s} {'gap':>8s} {'goal err':>9s}"
        f" {'success':>8s}",
    ]
    for name, row in summary["by_source"].items():
        lines.append(
            f"{name:28s} {row['num_plans']:4d} {row['median_action_abs_max']:7.2f}"
            f" {row['median_prediction_error_first_block']:7.1f}"
            f" {row['median_prediction_error_last_block']:7.1f} {row['median_predicted_norm']:6.2f}"
            f" {row['median_real_norm']:6.2f} {row['median_predicted_cost']:7.1f}"
            f" {row['median_real_cost']:7.1f} {row['median_optimism_gap']:8.1f}"
            f" {row['median_goal_error']:9.2f} {row['success_rate']:8.3f}"
        )
    lines += [
        "",
        "2. Ranking: Spearman(score, outcome) within a start, mean ± s.e. over starts;"
        " pick = the pool plan the score ranks first",
        f"{'score':32s} {'real C (pool)':>16s} {'goal err (pool)':>16s} {'goal err (late)':>16s}"
        f" {'pick success':>13s} {'pick goal err':>14s}",
    ]
    for name, row in summary["by_score"].items():
        a, b, c = (
            row["spearman_real_cost_pool"],
            row["spearman_goal_error_pool"],
            row["spearman_goal_error_late"],
        )
        lines.append(
            f"{name:32s} {a[0]:+.3f} ± {a[1]:.3f}  {b[0]:+.3f} ± {b[1]:.3f}"
            f"  {c[0]:+.3f} ± {c[1]:.3f}"
            f" {row['picked_success_rate']:13.3f} {row['picked_median_goal_error']:14.2f}"
        )
    lines.append(
        f"best plan in the pool succeeds for {summary['best_success_rate_in_pool']:.3f} of starts"
    )
    lines += ["", "3. Critic: min(Q₁, Q₂) at a plan's end against d(ẑ_H, z_g), within a start"]
    for name, row in summary["critic"].items():
        line = (
            f"{name}: median slope {row['median_slope_q_vs_end_distance']:+.3f}"
            f" (R² {row['median_r_squared']:.2f})"
        )
        if not np.isnan(row["effective_weight_on_end_distance"]):
            line += (
                "; J's weight on the end distance"
                f" 1 − γ^H·slope = {row['effective_weight_on_end_distance']:+.3f} (baseline: 1)"
            )
        lines.append(line)
    latent = summary["latent_cost_vs_task"]
    correlation = latent["spearman_real_cost_goal_error_pool"]
    lines += [
        "",
        f"4. Real latent cost vs task: Spearman {correlation[0]:+.3f} ± {correlation[1]:.3f}",
    ]
    for row in latent["success_by_real_cost"]:
        lines.append(
            f"   real C in [{row['low']:6.1f}, {row['high']:6.1f}]:"
            f" success {row['success_rate']:.3f}"
        )
    report = "\n".join(lines) + "\n"
    return report
