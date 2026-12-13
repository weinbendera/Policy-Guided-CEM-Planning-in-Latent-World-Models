"""Evaluate one method on Push-T: baseline CEM, SAC alone, or a guided-CEM variant.

    uv run python scripts/eval_planner.py --config-name=pusht_baseline seed=1
    sbatch -J pusht_baseline slurm/gpu.sbatch scripts/eval_planner.py --config-name=pusht_baseline

Configs are in `configs/eval_planner/`; the method is the config's `method` field
(docs/algorithms.md §3 table). Outputs go to the Hydra run directory.
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import logging
import pathlib

import hydra
import omegaconf
import stable_worldmodel as swm

from pgcem import data, environments, runs
from pgcem import world_model as world_model_lib
from pgcem.agents.sac import agent as sac_agent
from pgcem.evaluation import evaluate
from pgcem.planning import policy as policy_lib
from pgcem.planning import solver as solver_lib

_logger = logging.getLogger(__name__)

_METHOD_SETTINGS = {  # method: (uses an agent, N_π > 0, scoring)
    "baseline": (False, False, "cost"),
    "sac_only": (True, False, None),
    "proposals_only": (True, True, "cost"),
    "critic_only": (True, False, "objective"),
    "guided_cem": (True, True, "objective"),
}


@hydra.main(version_base=None, config_path="../configs/eval_planner", config_name=None)
def main(config: omegaconf.DictConfig) -> None:
    """Run the evaluation episodes for the configured method and save its metrics.

    Args:
        config: The composed experiment config.
    """
    uses_agent, uses_proposals, scoring = _METHOD_SETTINGS[config.method]
    if config.method != "sac_only":
        assert (config.cem.num_policy_samples > 0) == uses_proposals, config.method
        assert config.cem.scoring == scoring, config.method
    assert config.environment.num_envs == config.evaluation.num_episodes, (
        "dataset evaluation runs one environment per episode"
    )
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
    split_name = config.evaluation.episode_split
    episode_indices, start_steps = evaluate.sample_evaluation_episodes(
        dataset=dataset,
        episode_indices=None if split_name == "all" else episode_splits[split_name],
        num_episodes=config.evaluation.num_episodes,
        goal_offset_steps=config.evaluation.goal_offset_steps,
        rng=rng,
    )

    action_dim = environment.primitive_action_dim * config.planning.action_block  # A
    agent = None
    history_size = config.world_model.history_size  # h the policy tracks; an agent's own wins
    reward_kind, distance_scale = None, None  # J scores with the reward the agent trained with
    if uses_agent:
        agent, training_config = sac_agent.load_trained_agent(
            run_directory=pathlib.Path(hydra.utils.to_absolute_path(config.sac.run_directory)),
            checkpoint_name=config.sac.checkpoint,
            action_dim=action_dim,
            device=config.device,
        )
        history_size = training_config.world_model.history_size  # h, as the agent trained
        reward_kind = training_config.reward.kind
        distance_scale = training_config.reward.distance_scale  # s
        if scoring == "objective":
            assert config.sac.discount == training_config.sac.discount, "γ must match training"
    if config.method == "sac_only":
        solver = solver_lib.AgentSolver(
            world_model=world_model, environment=environment, agent=agent, device=config.device
        )
    else:
        solver = solver_lib.GuidedCEMSolver(
            world_model=world_model,
            environment=environment,
            num_samples=config.cem.num_samples,
            num_elites=config.cem.num_elites,
            num_iterations=config.cem.num_iterations,
            initial_action_std=config.cem.initial_action_std,
            generator=generator,
            device=config.device,
            agent=agent,
            num_policy_samples=config.cem.num_policy_samples,
            score_with_values=config.cem.scoring == "objective",
            discount=config.sac.discount,
            batch_size=config.cem.batch_size,
            context_size=config.cem.context_size,
            reward_kind=reward_kind,
            distance_scale=distance_scale,
            action_clip=config.cem.action_clip,
        )
    image_transform = data.image_transform(config.world_model.image_size)
    policy = policy_lib.HistoryWorldModelPolicy(
        solver=solver,
        config=swm.PlanConfig(**config.planning),
        process=normalizers,
        transform={"pixels": image_transform, "goal": image_transform},
        history_keys=environment.history_keys,
        history_size=history_size,
        action_block=config.planning.action_block,
    )
    world = environment.make_world(
        num_envs=config.environment.num_envs,
        max_episode_steps=2 * config.evaluation.eval_budget,
        image_size=config.world_model.image_size,
        seed=config.seed,
    )
    world.set_policy(policy)
    metrics = evaluate.evaluate_policy(
        world=world,
        environment=environment,
        dataset=dataset,
        episode_indices=episode_indices,
        start_steps=start_steps,
        goal_offset_steps=config.evaluation.goal_offset_steps,
        eval_budget=config.evaluation.eval_budget,
        output_directory=run_directory,
        save_videos=config.evaluation.save_videos,
    )
    _logger.info("%s seed %d: %s", config.method, config.seed, metrics)
    world.close()


if __name__ == "__main__":
    main()
