"""The offline Push-T dataset: loading it, normalizers, and start states with hindsight goals.

Dataset steps are environment steps; one action block is `action_block` (5) of them.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import stable_worldmodel as swm
import torch
from sklearn import preprocessing


def load_dataset(
    name: str, keys_to_cache: list[str], cache_dir: str | None
) -> swm.data.HDF5Dataset:
    """Open an offline dataset from `$STABLEWM_HOME/datasets/`, as `lewm/eval.py` does.

    Args:
        name: Dataset name, e.g. `pusht_expert_train`.
        keys_to_cache: Columns to load into memory, e.g. `["action", "proprio", "state"]`.
        cache_dir: Override for stable-worldmodel's cache directory; None uses the default.

    Returns:
        The dataset.
    """
    raise NotImplementedError


def fit_normalizers(
    dataset: swm.data.HDF5Dataset, keys: list[str]
) -> dict[str, preprocessing.StandardScaler]:
    """Fit a z-scoring normalizer per column, exactly as `lewm/eval.py` does.

    CEM searches, and agents act, in the z-scored action space these define. Goal
    columns (`goal_<key>`) share their key's normalizer; `pixels` is skipped.

    Args:
        dataset: The offline dataset.
        keys: Columns to fit, e.g. `["action", "proprio", "state"]`.

    Returns:
        Normalizers keyed by column name, including the `goal_` aliases.
    """
    raise NotImplementedError


def split_episodes(
    dataset: swm.data.HDF5Dataset,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, np.ndarray]:
    """Split the dataset's episodes into training, validation and test sets.

    Split by episode, never by row, so no trajectory is in two sets. The split depends only on
    `seed`, which every config sets to the same value: every run and every method sees the same
    episodes in each set. Training samples only from `train`, validation only from
    `validation`, and reported results only from `test`.

    Args:
        dataset: The offline dataset.
        validation_fraction: Share of episodes for validation (0.05).
        test_fraction: Share of episodes for test (0.05).
        seed: The split seed, separate from the run's `seed`.

    Returns:
        Episode indices keyed `train`, `validation` and `test`; disjoint, covering every episode.
    """
    raise NotImplementedError


def sample_start_and_goal_rows(
    dataset: swm.data.HDF5Dataset,
    episode_indices: np.ndarray,
    num_samples: int,
    min_goal_offset_steps: int,
    max_goal_offset_steps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample start states and hindsight goals from the same trajectories (§2, RELABEL GOAL).

    The goal is the frame Δ environment steps after the start, Δ uniform in
    [min_goal_offset_steps, max_goal_offset_steps] (5 and 75 on Push-T, covering the evaluation
    offsets 25, 50 and 75). Each start is drawn among rows at least Δ steps before its
    episode's end.

    Args:
        dataset: The offline dataset.
        episode_indices: Episodes to sample from: the training split.
        num_samples: Number of (start, goal) pairs.
        min_goal_offset_steps: Smallest Δ.
        max_goal_offset_steps: Largest Δ.
        rng: Source of randomness.

    Returns:
        Start row indices and goal row indices, each of shape (num_samples,).
    """
    raise NotImplementedError


def load_pixels(
    dataset: swm.data.HDF5Dataset,
    rows: np.ndarray,
    history_size: int,
    transform: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Load and normalize the frames ending at each row, for encoding.

    Args:
        dataset: The offline dataset.
        rows: Row index of the last frame of each window. Shape (B,).
        history_size: h, frames per window (rows near an episode start are padded).
        transform: The image transform from `lewm/eval.py` (ImageNet normalize, resize to 224).

    Returns:
        o for each window. Shape (B, h, 3, 224, 224).
    """
    raise NotImplementedError
