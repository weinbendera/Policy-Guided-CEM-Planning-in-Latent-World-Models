"""Train the goal-conditioned SAC agent inside the frozen LeWM (docs/algorithms.md §2).

    uv run python scripts/train_sac.py --config-name=pusht seed=1
    sbatch -J sac_pusht slurm/gpu.sbatch scripts/train_sac.py --config-name=pusht seed=1

Configs are in `configs/train_sac/`. The run directory gets checkpoints, `metrics.csv` and
`tensorboard/`. To resume a run that hit its time limit, relaunch into the same directory:

    ... hydra.run.dir=<run dir> training.resume_from=<run dir>/checkpoint_iter_<n>.pt
"""

from __future__ import annotations

import hydra
import omegaconf


@hydra.main(version_base=None, config_path="../configs/train_sac", config_name=None)
def main(config: omegaconf.DictConfig) -> None:
    """Train SAC from imagined rollouts, checkpointing as it goes.

    Steps, each calling `pgcem`:
    1. Set `os.environ["MUJOCO_GL"] = "egl"` at the very top of this file, before importing
       `pgcem` or stable-worldmodel.
    2. `runs.save_run_metadata`; `runs.make_generators` from `config.seed`.
    3. `environments.make_environment(config.environment.name)`; load the frozen world model,
       the dataset and its normalizers.
    4. Build `agents.sac.gaussian_policy.GaussianPolicy`, `agents.sac.twin_critic.TwinCritic`
       (and a target copy) and `agents.sac.agent.SACAgent`.
    5. Build `training.sac.trainer.SACTrainer`; if `config.training.resume_from` is set, call
       `load_checkpoint` on it; then `train()`. The trainer owns the loop, the replay buffer,
       `metrics.csv`, TensorBoard and checkpoints.

    Args:
        config: The composed experiment config.
    """
    raise NotImplementedError


if __name__ == "__main__":
    main()
