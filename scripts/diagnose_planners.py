"""Diagnose the planners on Push-T: LeWM's predictions, each score's ranking, the real outcome.

Not a reported result: `pgcem.evaluation.diagnostics` explains what it measures, and the
findings are in `docs/handoff.md`. One config per goal distance; ≈ 11 min on one T4 with 16 CPUs
for the simulator.

    sbatch -J diagnose_goal25 -c 16 slurm/gpu.sbatch scripts/diagnose_planners.py \
        --config-name=pusht_goal25

Outputs go to the Hydra run directory: `plans.npz`, `summary.json` and `report.txt`.
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import logging
import pathlib

import hydra
import numpy as np
import omegaconf

from pgcem import data, environments, runs
from pgcem import world_model as world_model_lib
from pgcem.agents.sac import agent as sac_agent
from pgcem.evaluation import diagnostics, evaluate

_logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs/diagnose_planners", config_name=None)
def main(config: omegaconf.DictConfig) -> None:
    """Sample the test starts, load the model and agents, and run the diagnostic.

    Args:
        config: The composed experiment config.
    """
    run_directory = runs.current_run_directory()
    runs.save_run_metadata(run_directory=run_directory, config=config)
    rng, generator = runs.make_generators(seed=config.seed, device=config.device)

    environment = environments.make_environment(config.environment.name)
    world_model = world_model_lib.load_frozen_world_model(
        checkpoint=config.world_model.checkpoint, device=config.device
    )
    dataset = data.load_dataset(
        name=config.dataset.name,
        keys_to_cache=list(config.dataset.keys_to_cache),
        cache_dir=config.dataset.cache_dir,
    )
    normalizers = data.fit_normalizers(dataset=dataset, keys=list(config.dataset.keys_to_cache))
    episode_splits = data.split_episodes(
        dataset=dataset,
        validation_fraction=config.dataset.split.validation_fraction,
        test_fraction=config.dataset.split.test_fraction,
        seed=config.dataset.split.seed,
    )
    episode_indices, start_steps = evaluate.sample_evaluation_episodes(
        dataset=dataset,
        episode_indices=episode_splits[config.evaluation.episode_split],
        num_episodes=config.evaluation.num_starts,
        goal_offset_steps=config.evaluation.goal_offset_steps,
        rng=rng,
    )
    start_rows = np.asarray(dataset.offsets)[episode_indices] + start_steps
    assert (
        dataset.get_col_data(data.episode_column_name(dataset))[start_rows] == episode_indices
    ).all()
    assert (dataset.get_col_data("step_idx")[start_rows] == start_steps).all()

    action_dim = environment.primitive_action_dim * config.planning.action_block  # A
    diagnosed_agents = []
    for agent_config in config.agents:
        agent, training_config = sac_agent.load_trained_agent(
            run_directory=pathlib.Path(hydra.utils.to_absolute_path(agent_config.run_directory)),
            checkpoint_name=agent_config.checkpoint,
            action_dim=action_dim,
            device=config.device,
        )
        assert agent_config.discount == training_config.sac.discount, "γ must match training"
        diagnosed_agents.append(
            diagnostics.DiagnosedAgent(
                name=agent_config.name,
                agent=agent,
                discount=agent_config.discount,
                reward_kind=training_config.reward.kind,
                distance_scale=training_config.reward.distance_scale,
            )
        )

    summary = diagnostics.run_diagnostic(
        world_model=world_model,
        environment=environment,
        diagnosed_agents=diagnosed_agents,
        critic_final_agent=config.diagnostic.critic_final_agent,
        dataset=dataset,
        action_normalizer=normalizers["action"],
        start_rows=start_rows,
        goal_offset_steps=config.evaluation.goal_offset_steps,
        history_size=config.world_model.history_size,
        image_size=config.world_model.image_size,
        horizon=config.planning.horizon,
        action_block=config.planning.action_block,
        num_samples=config.cem.num_samples,
        num_elites=config.cem.num_elites,
        num_iterations=config.cem.num_iterations,
        initial_action_std=config.cem.initial_action_std,
        num_policy_samples=config.cem.num_policy_samples,
        context_size=config.cem.context_size,
        num_gaussian_plans=config.diagnostic.num_gaussian_plans,
        num_final_candidates=config.diagnostic.num_final_candidates,
        num_proposal_plans=config.diagnostic.num_proposal_plans,
        chunk_size=config.diagnostic.chunk_size,
        plans_per_job=config.diagnostic.plans_per_job,
        num_workers=config.diagnostic.num_simulator_workers,
        terminal_weights=list(config.diagnostic.terminal_weights),
        generator=generator,
        device=config.device,
        output_directory=run_directory,
    )
    _logger.info("goal offset %d: %s", config.evaluation.goal_offset_steps, summary["critic"])


if __name__ == "__main__":
    main()
