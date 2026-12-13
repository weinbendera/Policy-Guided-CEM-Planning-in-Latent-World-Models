"""Evaluate one method on Push-T: baseline CEM, SAC alone, or a guided-CEM variant.

    uv run python scripts/eval_planner.py --config-name=pusht_baseline seed=1
    sbatch -J pusht_baseline slurm/gpu.sbatch scripts/eval_planner.py --config-name=pusht_baseline

Configs are in `configs/eval_planner/`; the method is the config's `method` field
(docs/algorithms.md §3 table). Outputs go to the Hydra run directory.
"""

from __future__ import annotations

import os

# Before stable-worldmodel or pgcem are imported: headless rendering on ROSIE (as lewm/eval.py).
os.environ["MUJOCO_GL"] = "egl"

import hydra  # noqa: E402
import omegaconf  # noqa: E402
import stable_worldmodel as swm  # noqa: E402

from pgcem import data, environments, runs  # noqa: E402
from pgcem import world_model as world_model_lib  # noqa: E402
from pgcem.evaluation import evaluate  # noqa: E402
from pgcem.planning import agent_solver  # noqa: E402
from pgcem.planning import solver as solver_lib  # noqa: E402
from pgcem.training.sac import trainer as sac_trainer  # noqa: E402

# Which of §3's two changes each planning method uses: (policy proposals, critic scoring).
_METHOD_TO_GUIDANCE = {
    "baseline": (False, False),
    "proposals_only": (True, False),
    "critic_only": (False, True),
    "guided_cem": (True, True),
}


@hydra.main(version_base=None, config_path="../configs/eval_planner", config_name=None)
def main(config: omegaconf.DictConfig) -> None:
    """Run the evaluation episodes for the configured method and save its metrics.

    Steps, each calling `pgcem`:
    1. `runs.save_run_metadata`; `runs.make_generators` from `config.seed`.
    2. `environments.make_environment(config.environment.name)`; load the frozen world model
       (`world_model`), the dataset and its normalizers (`data`).
    3. Draw the evaluation episodes from the configured split (`evaluate`).
    4. Build the solver for `config.method`: `planning.solver.GuidedCEMSolver`, with or without
       the agent loaded from `config.sac.run_directory` (`training.sac.trainer.load_trained_agent`);
       for `sac_only`, `planning.agent_solver.AgentSolver`, which acts with `agent.act`.
    5. Wrap it in `swm.policy.WorldModelPolicy` with `swm.PlanConfig(**config.planning)`, set it
       on `environment.make_world(...)`, and run `evaluation.evaluate.evaluate_policy` with the
       run directory as `output_directory`.

    Args:
        config: The composed experiment config.

    Raises:
        ValueError: If the environment count differs from the episode count, if the config's
            proposals or scoring do not match its method, or if J would use a γ other than
            the one the critics were trained with.
    """
    if config.environment.num_envs != config.evaluation.num_episodes:
        raise ValueError("Dataset evaluation runs one environment per episode.")
    run_directory = runs.current_run_directory()
    runs.save_run_metadata(run_directory, config)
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
    normalizers = data.fit_normalizers(dataset, keys=list(config.dataset.keys_to_cache))

    if config.evaluation.episode_split == "all":
        candidate_episodes = None  # upstream's protocol
    else:
        splits = data.split_episodes(
            dataset,
            validation_fraction=config.dataset.split.validation_fraction,
            test_fraction=config.dataset.split.test_fraction,
            seed=config.dataset.split.seed,
        )
        candidate_episodes = splits[config.evaluation.episode_split]
    episode_indices, start_steps = evaluate.sample_evaluation_episodes(
        dataset,
        episode_indices=candidate_episodes,
        num_episodes=config.evaluation.num_episodes,
        goal_offset_steps=config.evaluation.goal_offset_steps,
        rng=rng,
    )

    action_dim = config.planning.action_block * environment.primitive_action_dim  # A
    if config.method == "baseline":
        agent, history_size = None, None
    else:
        agent, agent_config = sac_trainer.load_trained_agent(
            run_directory=config.sac.run_directory,
            checkpoint_name=config.sac.checkpoint,
            action_dim=action_dim,
            device=config.device,
        )
        history_size = agent_config.world_model.history_size  # h, as the agent trained
        if config.cem.scoring == "objective" and config.sac.discount != agent_config.sac.discount:
            raise ValueError("J (Eq. 10) must use the γ the critics were trained with.")

    if config.method == "sac_only":
        solver = agent_solver.AgentSolver(
            world_model=world_model,
            environment=environment,
            agent=agent,
            history_size=history_size,
            device=config.device,
        )
    else:
        uses_proposals, uses_values = _METHOD_TO_GUIDANCE[config.method]
        if uses_proposals != (config.cem.num_policy_samples > 0) or uses_values != (
            config.cem.scoring == "objective"
        ):
            raise ValueError(f"cem.num_policy_samples and cem.scoring contradict {config.method}.")
        solver = solver_lib.GuidedCEMSolver(
            world_model=world_model,
            environment=environment,
            num_samples=config.cem.num_samples,
            num_elites=config.cem.num_elites,
            num_iterations=config.cem.num_iterations,
            initial_action_std=config.cem.initial_action_std,
            batch_size=config.cem.batch_size,
            generator=generator,
            device=config.device,
            agent=agent,
            history_size=history_size,
            num_policy_samples=config.cem.num_policy_samples,
            score_with_values=uses_values,
            discount=config.sac.discount,
        )
    image_transform = world_model_lib.make_image_transform(config.world_model.image_size)
    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=swm.PlanConfig(**config.planning),
        process=normalizers,
        transform={"pixels": image_transform, "goal": image_transform},
    )
    world = environment.make_world(
        num_envs=config.environment.num_envs,
        max_episode_steps=2 * config.evaluation.eval_budget,  # as lewm/eval.py
        image_size=config.world_model.image_size,
    )
    world.set_policy(policy)
    evaluate.evaluate_policy(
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


if __name__ == "__main__":
    main()
