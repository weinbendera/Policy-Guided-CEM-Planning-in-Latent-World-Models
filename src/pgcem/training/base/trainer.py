"""The training loop shared by every trainer: iterations, logging, checkpoints, validation.

Subclasses (`training.sac.trainer.SACTrainer`) supply how data is collected, how the models are
updated on it, what a checkpoint holds, and how to validate. Everything a run writes goes in its
run directory: `checkpoint_*.pt`, `metrics.csv`, and `tensorboard/<launch time>/`.
"""

from __future__ import annotations

import abc
import logging
import os
import time

import omegaconf
import torch

from pgcem.training.base import metrics_logger

_logger = logging.getLogger(__name__)


class BaseTrainer(abc.ABC):
    """The outer training loop shared by every trainer.

    Each iteration collects data, trains on it unless the subclass asks to skip, checkpoints
    every `save_every` iterations, validates on the first iteration and every
    `validation.every` iterations, and logs the iteration's metrics. After `load_checkpoint`,
    `train` resumes from the iteration after the checkpoint's.

    Metric names group by prefix, in the CSV and in TensorBoard: `train/` (collection stats),
    `loss/` (update stats), `validation/`, `time/`.

    Subclasses implement `_collect_data`, `_update`, `_should_skip_training`, `_state_dict`,
    `_load_state_dict`, `_validate`, `selection_metric` and `is_higher_better`.

    Args:
        config: The experiment config: top-level `device`, and `training` with
            `num_iterations`, `save_every` and `validation` (`every`, 0 for never; `save_best`).
        run_directory: This run's output directory (from `runs.current_run_directory`).

    Attributes:
        config: The experiment config.
        device: The device training runs on.
        num_iterations: The number of training iterations.
    """

    def __init__(self, config: omegaconf.DictConfig, run_directory: str) -> None:
        self.config = config
        training_config = config.training
        self.device = torch.device(config.device)
        self.num_iterations = int(training_config.num_iterations)

        self._run_directory = run_directory
        self._save_every = int(training_config.save_every)
        self._validation_every = int(training_config.validation.every)
        self._save_best = bool(training_config.validation.save_best)
        self._best_validation_score: float | None = None  # the best selection metric so far

        # metrics.csv sits next to the checkpoints; each launch gets its own TensorBoard run
        self._metrics_logger = metrics_logger.MetricsLogger(
            csv_path=os.path.join(run_directory, "metrics.csv"),
            tensorboard_directory=os.path.join(
                run_directory, "tensorboard", time.strftime("%Y%m%d-%H%M%S")
            ),
        )
        self._metrics_logger.log_config(
            config_yaml=omegaconf.OmegaConf.to_yaml(config, resolve=True)
        )

        self._global_step = 0  # gradient steps taken; subclasses increment it
        self._current_iteration = 0  # the last completed iteration

    def train(self) -> None:
        """Runs every remaining iteration, then saves a final checkpoint."""
        for iteration in range(self._current_iteration + 1, self.num_iterations + 1):
            iteration_start_time = time.time()
            _logger.info("=== Iteration %d / %d ===", iteration, self.num_iterations)
            iteration_metrics: dict[str, float] = {"iteration": iteration}

            # COLLECT
            collection_start_time = time.time()
            collection_stats = self._collect_data(iteration=iteration)
            iteration_metrics["time/collect_seconds"] = time.time() - collection_start_time
            iteration_metrics.update(
                {f"train/{name}": value for name, value in collection_stats.items()}
            )

            if self._should_skip_training():
                _logger.info("Skipping training this iteration.")
            else:
                # TRAIN
                update_start_time = time.time()
                update_stats = self._update(iteration=iteration)
                iteration_metrics["time/update_seconds"] = time.time() - update_start_time
                iteration_metrics.update(
                    {f"loss/{name}": value for name, value in update_stats.items()}
                )

                # CHECKPOINT
                if iteration % self._save_every == 0:
                    self.save_checkpoint(
                        path=os.path.join(
                            self._run_directory, f"checkpoint_iter_{iteration:05d}.pt"
                        ),
                        iteration=iteration,
                    )

                # VALIDATE
                if self._validation_every > 0 and (
                    iteration == 1 or iteration % self._validation_every == 0
                ):
                    iteration_metrics.update(self._run_validation(iteration=iteration))

            # LOG
            self._metrics_logger.log(iteration_metrics)
            self._current_iteration = iteration
            elapsed_seconds = time.time() - iteration_start_time
            remaining_minutes = (self.num_iterations - iteration) * elapsed_seconds / 60
            _logger.info(
                "Iteration %d done in %.1fs (ETA %.1f min).",
                iteration,
                elapsed_seconds,
                remaining_minutes,
            )

        self.save_checkpoint(
            path=os.path.join(self._run_directory, "checkpoint_final.pt"),
            iteration=self.num_iterations,
        )
        _logger.info("Training complete.")
        self._metrics_logger.close()

    @abc.abstractmethod
    def _collect_data(self, iteration: int) -> dict[str, float]:
        """Gathers this iteration's training data.

        Args:
            iteration: The current iteration, from 1.

        Returns:
            Statistics for logging, logged as `train/<name>`.
        """

    @abc.abstractmethod
    def _update(self, iteration: int) -> dict[str, float]:
        """Runs this iteration's gradient updates on the collected data.

        Args:
            iteration: The current iteration, from 1.

        Returns:
            Losses and other update statistics, logged as `loss/<name>`.
        """

    @abc.abstractmethod
    def _should_skip_training(self) -> bool:
        """Whether this iteration should collect data only, e.g. while a buffer fills.

        Returns:
            True to skip training, checkpointing and validation this iteration.
        """

    @abc.abstractmethod
    def _state_dict(self) -> dict[str, object]:
        """Everything the subclass needs to resume: networks, optimizers, schedules.

        Returns:
            A dict that `_load_state_dict` accepts.
        """

    @abc.abstractmethod
    def _load_state_dict(self, state: dict[str, object]) -> None:
        """Restores what `_state_dict` saved.

        Args:
            state: The subclass state from a checkpoint.
        """

    @abc.abstractmethod
    def _validate(self, iteration: int) -> dict[str, float]:
        """Measures the current models, e.g. by playing episodes.

        Args:
            iteration: The current iteration.

        Returns:
            Metrics, logged as `validation/<name>`. Must include `selection_metric`.
        """

    @property
    @abc.abstractmethod
    def selection_metric(self) -> str:
        """The `_validate` metric that picks `checkpoint_best.pt`."""

    @property
    @abc.abstractmethod
    def is_higher_better(self) -> bool:
        """Whether a larger `selection_metric` is better."""

    def _run_validation(self, iteration: int) -> dict[str, float]:
        """Validates, and keeps the best checkpoint by `selection_metric`.

        Args:
            iteration: The current iteration.

        Returns:
            The subclass's metrics as `validation/<name>`, plus `validation/best_<metric>`, the
            best value so far.
        """
        metrics = self._validate(iteration=iteration)
        score = metrics[self.selection_metric]
        is_improved = self._best_validation_score is None or (
            score > self._best_validation_score
            if self.is_higher_better
            else score < self._best_validation_score
        )
        if is_improved:
            self._best_validation_score = score
            if self._save_best:
                self.save_checkpoint(
                    path=os.path.join(self._run_directory, "checkpoint_best.pt"),
                    iteration=iteration,
                )
        _logger.info(
            "Validation, iteration %d: %s (best %s %.4g)",
            iteration,
            ", ".join(f"{name} {value:.4g}" for name, value in metrics.items()),
            self.selection_metric,
            self._best_validation_score,
        )
        validation_metrics = {f"validation/{name}": value for name, value in metrics.items()}
        validation_metrics[f"validation/best_{self.selection_metric}"] = self._best_validation_score
        return validation_metrics

    def save_checkpoint(self, path: str, iteration: int) -> None:
        """Saves the training state: the subclass's state, iteration, step count, best score.

        The config goes with it, so a checkpoint records the run that made it.

        Args:
            path: The file to write.
            iteration: The last completed iteration.
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        checkpoint = {
            "iteration": iteration,
            "global_step": self._global_step,
            "best_validation_score": self._best_validation_score,
            "trainer_state": self._state_dict(),
            "config": omegaconf.OmegaConf.to_container(self.config, resolve=True),
        }
        torch.save(checkpoint, path)
        _logger.info("Checkpoint saved to %s (iteration %d).", path, iteration)

    def load_checkpoint(self, path: str) -> None:
        """Restores the full training state, so `train` resumes after the checkpoint's iteration.

        `metrics.csv` in the run directory keeps its rows up to that iteration, so resume into
        the same run directory (override `hydra.run.dir` to the original one).

        Args:
            path: The checkpoint file.

        Raises:
            FileNotFoundError: If path does not exist.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location=self.device)
        self._load_state_dict(checkpoint["trainer_state"])
        self._global_step = int(checkpoint["global_step"])
        self._current_iteration = int(checkpoint["iteration"])
        self._best_validation_score = checkpoint["best_validation_score"]
        self._metrics_logger.resume(up_to_iteration=self._current_iteration)
        _logger.info("Resumed from %s after iteration %d.", path, self._current_iteration)
