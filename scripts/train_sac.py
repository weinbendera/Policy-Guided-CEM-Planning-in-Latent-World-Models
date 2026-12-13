"""Train the goal-conditioned SAC agent inside the frozen LeWM (docs/algorithms.md §2).

    uv run python scripts/train_sac.py --config-name=pusht seed=1
    sbatch -J sac_pusht slurm/gpu.sbatch scripts/train_sac.py --config-name=pusht seed=1

Configs are in `configs/train_sac/`. The run directory gets checkpoints, `metrics.csv` and
`tensorboard/`. To resume a run that hit its time limit, relaunch into the same directory:

    ... hydra.run.dir=<run dir> training.resume_from=<run dir>/checkpoint_iter_<n>.pt

The first run encodes every dataset frame once into `$STABLEWM_HOME/latents/` (about half an
hour); later runs load that file.
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import logging
import pathlib

import hydra
import omegaconf
import stable_worldmodel as swm
import torch

from pgcem import data, environments, runs
from pgcem import world_model as world_model_lib
from pgcem.agents.sac import agent as sac_agent
from pgcem.training.sac import trainer as sac_trainer

_logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs/train_sac", config_name=None)
def main(config: omegaconf.DictConfig) -> None:
    """Train SAC from imagined rollouts, checkpointing as it goes.

    Args:
        config: The composed experiment config.
    """
    run_directory = runs.current_run_directory()
    runs.save_run_metadata(run_directory=run_directory, config=config)
    rng, generator = runs.make_generators(seed=config.seed, device=config.device)
    torch.manual_seed(config.seed)  # the networks' initial weights come from torch's global RNG

    environment = environments.make_environment(config.environment.name)
    world_model = world_model_lib.load_frozen_world_model(
        checkpoint=config.world_model.checkpoint, device=config.device
    )
    # h may be shorter than the predictor's context; imagination grows the predictor's window
    assert config.world_model.history_size <= world_model_lib.history_size(world_model)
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
    latent_cache_directory = pathlib.Path(
        config.frame_latents.cache_dir or swm.data.utils.get_cache_dir(sub_folder="latents")
    )
    checkpoint_name = config.world_model.checkpoint.replace("/", "_")
    frame_latents = data.load_or_encode_frame_latents(
        dataset=dataset,
        world_model=world_model,
        image_size=config.world_model.image_size,
        cache_path=latent_cache_directory / f"{config.dataset.name}__{checkpoint_name}.npy",
        batch_size=config.frame_latents.encode_batch_size,
        num_workers=config.frame_latents.num_workers,
        num_check_frames=config.frame_latents.num_check_frames,
        check_tolerance=config.frame_latents.check_tolerance,
        device=config.device,
    )

    action_dim = environment.primitive_action_dim * config.world_model.action_block  # A
    agent = sac_agent.build_sac_agent(config=config, action_dim=action_dim, device=config.device)
    trainer = sac_trainer.SACTrainer(
        config=config,
        run_directory=str(run_directory),
        agent=agent,
        world_model=world_model,
        environment=environment,
        dataset=dataset,
        normalizers=normalizers,
        episode_splits=episode_splits,
        frame_latents=frame_latents,
        rng=rng,
        generator=generator,
    )
    if config.training.resume_from is not None:
        trainer.load_checkpoint(config.training.resume_from)
    trainer.train()


if __name__ == "__main__":
    main()
