"""Run bookkeeping for entry points: seeding, the run directory, and what each run records.

Hydra creates the run directory from the config's `hydra.run.dir`
(`outputs/<script>/<experiment>/<timestamp>/`); these helpers fill it.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import socket
import subprocess

import numpy as np
import omegaconf
import torch
from hydra.core import hydra_config


def make_generators(seed: int, device: str) -> tuple[np.random.Generator, torch.Generator]:
    """The run's only sources of randomness, both from the config's `seed`.

    Library functions take one of these as an argument; nothing calls global seeding.

    Args:
        seed: The config's `seed`.
        device: Device for the torch generator.

    Returns:
        A NumPy generator and a torch generator.
    """
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    return rng, generator


def current_run_directory() -> pathlib.Path:
    """The directory Hydra created for this run (`HydraConfig.get().runtime.output_dir`)."""
    run_directory = pathlib.Path(hydra_config.HydraConfig.get().runtime.output_dir)
    return run_directory


def _git_output(arguments: list[str]) -> str | None:
    """Output of a git command run at the repository root, or None outside a git checkout.

    Args:
        arguments: The git arguments, e.g. `["rev-parse", "HEAD"]`.
    """
    repository_root = pathlib.Path(__file__).resolve().parents[2]
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repository_root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    output = completed.stdout.strip()
    return output


def save_run_metadata(run_directory: pathlib.Path, config: omegaconf.DictConfig) -> None:
    """Record what produced the run: resolved config, git commit, dirty flag, Slurm job.

    Writes `config.yaml` (resolved) and `metadata.json` (commit, whether the tree was dirty,
    `SLURM_JOB_ID` if set, host, start time).

    Args:
        run_directory: This run's output directory.
        config: The experiment config.
    """
    run_directory.mkdir(parents=True, exist_ok=True)
    omegaconf.OmegaConf.save(config=config, f=run_directory / "config.yaml", resolve=True)
    git_status = _git_output(["status", "--porcelain"])
    metadata = {
        "git_commit": _git_output(["rev-parse", "HEAD"]),
        "git_dirty": None if git_status is None else bool(git_status),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "host": socket.gethostname(),
        "start_time": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with open(run_directory / "metadata.json", "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
