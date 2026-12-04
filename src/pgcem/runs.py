"""Run bookkeeping for entry points: seeding, the run directory, and what each run records.

Hydra creates the run directory from the config's `hydra.run.dir`
(`outputs/<script>/<experiment>/<timestamp>/`); these helpers fill it.
"""

from __future__ import annotations

import pathlib

import numpy as np
import omegaconf
import torch


def make_generators(seed: int, device: str) -> tuple[np.random.Generator, torch.Generator]:
    """The run's only sources of randomness, both from the config's `seed`.

    Library functions take one of these as an argument; nothing calls global seeding.

    Args:
        seed: The config's `seed`.
        device: Device for the torch generator.

    Returns:
        A NumPy generator and a torch generator.
    """
    raise NotImplementedError


def current_run_directory() -> pathlib.Path:
    """The directory Hydra created for this run (`HydraConfig.get().runtime.output_dir`)."""
    raise NotImplementedError


def save_run_metadata(run_directory: pathlib.Path, config: omegaconf.DictConfig) -> None:
    """Record what produced the run: resolved config, git commit, dirty flag, Slurm job.

    Writes `config.yaml` (resolved) and `metadata.json` (commit, whether the tree was dirty,
    `SLURM_JOB_ID` if set, host, start time).

    Args:
        run_directory: This run's output directory.
        config: The experiment config.
    """
    raise NotImplementedError
