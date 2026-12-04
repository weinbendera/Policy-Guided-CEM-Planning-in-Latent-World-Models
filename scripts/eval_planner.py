"""Evaluate one method on Push-T: baseline CEM, SAC alone, or a guided-CEM variant.

    uv run python scripts/eval_planner.py --config-name=pusht_baseline seed=1
    sbatch -J pusht_baseline slurm/gpu.sbatch scripts/eval_planner.py --config-name=pusht_baseline

Configs are in `configs/eval_planner/`; the method is the config's `method` field
(docs/algorithms.md §3 table). Outputs go to the Hydra run directory.
"""

from __future__ import annotations

import hydra
import omegaconf


@hydra.main(version_base=None, config_path="../configs/eval_planner", config_name=None)
def main(config: omegaconf.DictConfig) -> None:
    """Run the evaluation episodes for the configured method and save its metrics.

    Steps, each calling `pgcem`:
    1. Set `os.environ["MUJOCO_GL"] = "egl"` at the very top of this file, before importing
       `pgcem` or stable-worldmodel (headless rendering on ROSIE; `lewm/eval.py` does the same).
    2. `runs.save_run_metadata`; `runs.make_generators` from `config.seed`.
    3. `environments.make_environment(config.environment.name)`; load the frozen world model
       (`world_model`), the dataset and its normalizers (`data`).
    4. Build the solver for `config.method`: `planning.solver.GuidedCEMSolver`, with or without
       the agent (`agents.sac.agent.SACAgent`) loaded from `config.sac.run_directory`; for
       `sac_only`, a policy that acts with `agent.act` instead.
    5. Wrap it in `swm.policy.WorldModelPolicy` with `swm.PlanConfig(**config.planning)`, set it
       on `environment.make_world(...)`, and run `evaluation.evaluate.evaluate_policy` with the
       run directory as `output_directory`.

    Args:
        config: The composed experiment config.
    """
    raise NotImplementedError


if __name__ == "__main__":
    main()
