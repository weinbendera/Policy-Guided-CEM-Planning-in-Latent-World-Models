"""Train the goal-conditioned SAC agent inside the frozen LeWM (docs/algorithms.md §2).

    uv run python scripts/train_sac.py --config-name=pusht seed=1
    sbatch -J sac_pusht slurm/gpu.sbatch scripts/train_sac.py --config-name=pusht seed=1

Configs are in `configs/train_sac/`. The run directory gets checkpoints, `metrics.csv` and
`tensorboard/`. To resume a run that hit its time limit, relaunch into the same directory:

    ... hydra.run.dir=<run dir> training.resume_from=<run dir>/checkpoint_iter_<n>.pt
"""

from __future__ import annotations

import copy
import os

# Before stable-worldmodel or pgcem are imported: headless rendering on ROSIE (as lewm/eval.py).
os.environ["MUJOCO_GL"] = "egl"

import hydra  # noqa: E402
import omegaconf  # noqa: E402

from pgcem import data, environments, runs  # noqa: E402
from pgcem import world_model as world_model_lib  # noqa: E402
from pgcem.agents.sac import agent as sac_agent  # noqa: E402
from pgcem.agents.sac import gaussian_policy, twin_critic  # noqa: E402
from pgcem.training.sac import trainer as sac_trainer  # noqa: E402


@hydra.main(version_base=None, config_path="../configs/train_sac", config_name=None)
def main(config: omegaconf.DictConfig) -> None:
    """Train SAC from imagined rollouts, checkpointing as it goes.

    Steps, each calling `pgcem`:
    1. `runs.save_run_metadata`; `runs.make_generators` from `config.seed`.
    2. `environments.make_environment(config.environment.name)`; load the frozen world model,
       the dataset, its normalizers and its episode split.
    3. Build `agents.sac.gaussian_policy.GaussianPolicy`, `agents.sac.twin_critic.TwinCritic`
       (and a target copy) and `agents.sac.agent.SACAgent`.
    4. Build `training.sac.trainer.SACTrainer`; if `config.training.resume_from` is set, call
       `load_checkpoint` on it; then `train()`. The trainer owns the loop, the replay buffer,
       `metrics.csv`, TensorBoard and checkpoints.

    Args:
        config: The composed experiment config.
    """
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
    episode_splits = data.split_episodes(
        dataset,
        validation_fraction=config.dataset.split.validation_fraction,
        test_fraction=config.dataset.split.test_fraction,
        seed=config.dataset.split.seed,
    )

    action_dim = config.world_model.action_block * environment.primitive_action_dim  # A
    policy = gaussian_policy.GaussianPolicy(
        latent_dim=config.world_model.latent_dim,
        history_size=config.world_model.history_size,
        action_dim=action_dim,
        hidden_dim=config.policy.hidden_dim,
        num_hidden_layers=config.policy.num_hidden_layers,
        action_scale=config.policy.action_scale,
        log_std_bounds=tuple(config.policy.log_std_bounds),
    ).to(config.device)
    critics = twin_critic.TwinCritic(
        latent_dim=config.world_model.latent_dim,
        history_size=config.world_model.history_size,
        action_dim=action_dim,
        hidden_dim=config.critic.hidden_dim,
        num_hidden_layers=config.critic.num_hidden_layers,
    ).to(config.device)  # Q₁, Q₂
    target_critics = copy.deepcopy(critics)  # Q̄₁, Q̄₂
    agent = sac_agent.SACAgent(
        policy=policy,
        critics=critics,
        target_critics=target_critics,
        discount=config.sac.discount,
        learning_rate=config.sac.learning_rate,
        target_update_rate=config.sac.target_update_rate,
        initial_temperature=config.sac.initial_temperature,
        learn_temperature=config.sac.learn_temperature,
        target_entropy=config.sac.target_entropy,
    )

    trainer = sac_trainer.SACTrainer(
        config=config,
        run_directory=run_directory,
        agent=agent,
        world_model=world_model,
        environment=environment,
        dataset=dataset,
        normalizers=normalizers,
        episode_splits=episode_splits,
        rng=rng,
        generator=generator,
    )
    if config.training.resume_from is not None:
        trainer.load_checkpoint(config.training.resume_from)
    trainer.train()


if __name__ == "__main__":
    main()
