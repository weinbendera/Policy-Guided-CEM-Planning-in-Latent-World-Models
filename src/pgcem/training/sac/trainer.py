"""The SAC training loop: imagine from fresh start states, then update (docs/algorithms.md §2).

One iteration is one round of the §2 pseudocode: # SAMPLE START, # RELABEL GOAL and # IMAGINE
into the replay buffer (`_collect_data`), then `sac.updates_per_iteration` agent updates
(`_update`). The outer loop, logging and checkpoints come from `training.base.trainer`.
"""

from __future__ import annotations

import numpy as np
import omegaconf
import stable_worldmodel as swm
import torch
from sklearn import preprocessing
from stable_worldmodel.wm import lewm

from pgcem.agents.sac import agent as sac_agent
from pgcem.environments.base import env as base_env
from pgcem.training.base import trainer


class SACTrainer(trainer.BaseTrainer):
    """Trains the goal-conditioned SAC agent inside the frozen LeWM.

    Training is skipped until the buffer holds one batch. The replay buffer is not
    checkpointed: after a resume it refills from new imagined rollouts.

    Args:
        config: The experiment config (`configs/train_sac/`).
        run_directory: This run's output directory.
        agent: The SAC agent to train.
        world_model: The frozen LeWM.
        environment: The task, for its decision states and for validation episodes.
        dataset: The offline dataset start states and hindsight goals come from.
        normalizers: The z-scoring normalizers from `data.fit_normalizers`.
        episode_splits: From `data.split_episodes`: imagination starts only from `train`,
            validation only from `validation`; `test` is never touched during training.
        rng: NumPy source of start states and goal offsets.
        generator: Torch source of the policy's noise.
    """

    def __init__(
        self,
        config: omegaconf.DictConfig,
        run_directory: str,
        agent: sac_agent.SACAgent,
        world_model: lewm.LeWM,
        environment: base_env.Environment,
        dataset: swm.data.HDF5Dataset,
        normalizers: dict[str, preprocessing.StandardScaler],
        episode_splits: dict[str, np.ndarray],
        rng: np.random.Generator,
        generator: torch.Generator,
    ) -> None:
        super().__init__(config=config, run_directory=run_directory)
        raise NotImplementedError

    def _collect_data(self, iteration: int) -> dict[str, float]:
        """One imagination round into the replay buffer.

        # SAMPLE START and # RELABEL GOAL with `data.sample_start_and_goal_rows`, encoded into
        decision states; # IMAGINE with `imagination.imagine_transitions`.

        Args:
            iteration: The current iteration, from 1.

        Returns:
            `mean_reward`, `mean_final_goal_distance` (d(ẑ, z_g) at the rollout's end),
            `buffer_size`.
        """
        raise NotImplementedError

    def _update(self, iteration: int) -> dict[str, float]:
        """`sac.updates_per_iteration` calls of `SACAgent.update` on replay minibatches.

        Args:
            iteration: The current iteration, from 1.

        Returns:
            The agent's update metrics, averaged over the iteration's updates.
        """
        raise NotImplementedError

    def _should_skip_training(self) -> bool:
        """True until the replay buffer holds `sac.batch_size` transitions."""
        raise NotImplementedError

    def _state_dict(self) -> dict[str, object]:
        """The agent's state (`SACAgent.state_dict`) and both random generators' states."""
        raise NotImplementedError

    def _load_state_dict(self, state: dict[str, object]) -> None:
        """Restore what `_state_dict` saved.

        Args:
            state: The trainer state from a checkpoint.
        """
        raise NotImplementedError

    def _validate(self, iteration: int) -> dict[str, float]:
        """Validate with `evaluation.evaluate.evaluate_policy`, the same path as test time.

        Plays `training.validation.num_episodes` real episodes acting with `agent.act` (the
        agent alone, no planning), scored by `environment.metrics`.

        Args:
            iteration: The current iteration.

        Returns:
            The environment's metrics, e.g. `success_rate` and Push-T's position error.
        """
        raise NotImplementedError

    @property
    def selection_metric(self) -> str:
        """`environment.metrics.selection_metric`."""
        raise NotImplementedError

    @property
    def is_higher_better(self) -> bool:
        """`environment.metrics.is_higher_better`."""
        raise NotImplementedError
