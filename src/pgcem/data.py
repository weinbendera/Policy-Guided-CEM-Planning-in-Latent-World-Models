"""The offline Push-T dataset: loading it, normalizers, and start states with hindsight goals.

Dataset steps are environment steps; one action block is `action_block` (5) of them.
"""

from __future__ import annotations

import pathlib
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
    cache_root = pathlib.Path(cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(name, keys_to_cache=list(keys_to_cache), cache_dir=cache_root)
    return dataset


def episode_column(dataset: swm.data.HDF5Dataset) -> str:
    """The column holding each row's episode index: `episode_idx`, or `ep_idx` in older data."""
    column = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    return column


def episode_lengths(dataset: swm.data.HDF5Dataset, episodes: np.ndarray) -> np.ndarray:
    """Steps in each episode, as `lewm/eval.py`'s `get_episodes_length`: max `step_idx` + 1.

    Args:
        dataset: The offline dataset.
        episodes: Episode indices. Shape (E,).

    Returns:
        Their lengths in environment steps. Shape (E,).
    """
    row_episodes = dataset.get_col_data(episode_column(dataset))
    row_steps = dataset.get_col_data("step_idx")
    last_steps = np.full(int(row_episodes.max()) + 1, -1, dtype=np.int64)
    np.maximum.at(last_steps, row_episodes.astype(np.int64), row_steps.astype(np.int64))
    lengths = last_steps[np.asarray(episodes, dtype=np.int64)] + 1
    return lengths


def fit_normalizers(
    dataset: swm.data.HDF5Dataset, keys: list[str]
) -> dict[str, preprocessing.StandardScaler]:
    """Fit a z-scoring normalizer per column, exactly as `lewm/eval.py` does.

    CEM searches, and agents act, in the z-scored action space these define. Goal
    columns (`goal_<key>`) share their key's normalizer; `pixels` is skipped. As upstream,
    `action` gets no goal alias, and rows with a NaN are left out of the fit.

    Args:
        dataset: The offline dataset.
        keys: Columns to fit, e.g. `["action", "proprio", "state"]`.

    Returns:
        Normalizers keyed by column name, including the `goal_` aliases.
    """
    normalizers: dict[str, preprocessing.StandardScaler] = {}
    for key in keys:
        if key == "pixels":
            continue
        column = dataset.get_col_data(key)
        column = column[~np.isnan(column).any(axis=1)]
        normalizer = preprocessing.StandardScaler()
        normalizer.fit(column)
        normalizers[key] = normalizer
        if key != "action":
            normalizers[f"goal_{key}"] = normalizer
    return normalizers


def largest_normalized_action(
    dataset: swm.data.HDF5Dataset, action_normalizer: preprocessing.StandardScaler
) -> float:
    """c, the largest |z-scored action| in the dataset (Eq. 4), to set `policy.action_scale`.

    Measured once per dataset (roadmap step 1): `c · tanh` then covers every action the data
    holds, in the space CEM searches.

    Args:
        dataset: The offline dataset.
        action_normalizer: The `action` normalizer from `fit_normalizers`.

    Returns:
        c, over every row and action dimension (rows with a NaN left out, as in the fit).
    """
    actions = dataset.get_col_data("action")
    actions = actions[~np.isnan(actions).any(axis=1)]
    action_scale = float(np.abs(action_normalizer.transform(actions)).max())  # c
    return action_scale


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
    episodes = np.unique(dataset.get_col_data(episode_column(dataset)))
    shuffled = np.random.default_rng(seed).permutation(episodes)
    num_test = round(test_fraction * len(episodes))
    num_validation = round(validation_fraction * len(episodes))
    splits = {
        "test": np.sort(shuffled[:num_test]),
        "validation": np.sort(shuffled[num_test : num_test + num_validation]),
        "train": np.sort(shuffled[num_test + num_validation :]),
    }
    return splits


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

    Raises:
        ValueError: If no episode is longer than the largest Δ.
    """
    row_episodes = dataset.get_col_data(episode_column(dataset)).astype(np.int64)
    candidate_rows = np.nonzero(np.isin(row_episodes, episode_indices))[0]
    candidate_steps = dataset.get_col_data("step_idx")[candidate_rows].astype(np.int64)
    candidate_lengths = episode_lengths(dataset, row_episodes[candidate_rows])
    steps_to_end = candidate_lengths - 1 - candidate_steps  # steps after each row in its episode
    if steps_to_end.max() < max_goal_offset_steps:
        raise ValueError(f"No episode has {max_goal_offset_steps} steps after a start.")

    # Sorted by steps to the end, the starts valid for Δ are a suffix: draw uniformly in it.
    order = np.argsort(steps_to_end, kind="stable")
    sorted_rows = candidate_rows[order]
    sorted_steps_to_end = steps_to_end[order]
    goal_offset_steps = rng.integers(
        min_goal_offset_steps, max_goal_offset_steps, size=num_samples, endpoint=True
    )  # Δ, (num_samples,)
    first_valid = np.searchsorted(sorted_steps_to_end, goal_offset_steps, side="left")
    chosen = rng.integers(first_valid, len(sorted_rows))  # uniform in each Δ's valid starts
    start_rows = sorted_rows[chosen]
    goal_rows = start_rows + goal_offset_steps  # an episode's rows are consecutive steps
    return start_rows, goal_rows


def history_rows(
    dataset: swm.data.HDF5Dataset, rows: np.ndarray, history_size: int, action_block: int
) -> np.ndarray:
    """Rows of the h frames ending at each row, one action block apart.

    The latent history z_{t−h+1:t} counts action blocks, so its frames are `action_block`
    environment steps apart. Windows that would reach before their episode's first row repeat
    that row instead.

    Args:
        dataset: The offline dataset.
        rows: Row of the newest frame of each window. Shape (B,).
        history_size: h, frames per window.
        action_block: Environment steps per action block (5).

    Returns:
        Rows of each window's frames, oldest first. Shape (B, h).
    """
    rows = np.asarray(rows, dtype=np.int64)
    steps_into_episode = dataset.get_col_data("step_idx")[rows].astype(np.int64)  # (B,)
    steps_back = action_block * np.arange(history_size - 1, -1, -1)  # (h,), oldest first
    window_rows = rows[:, None] - np.minimum(steps_back[None, :], steps_into_episode[:, None])
    return window_rows


def _read_rows(dataset: swm.data.HDF5Dataset, column: str, rows: np.ndarray) -> np.ndarray:
    """Read the given rows of one column straight from the HDF5 file, in any order.

    HDF5 fancy indexing needs increasing, unique indices, and `get_row_data` reads every column
    (pixels included), so read the sorted unique rows of this column alone and re-expand.

    Args:
        dataset: The offline dataset.
        column: The column to read, e.g. `pixels`.
        rows: Row indices, any shape and order.

    Returns:
        The values. Shape rows.shape + the column's per-row shape.
    """
    unique_rows, inverse = np.unique(rows, return_inverse=True)
    dataset._open()  # stable-worldmodel opens the file lazily
    values = dataset.h5_file[column][unique_rows][inverse.reshape(-1)]
    values = values.reshape(*rows.shape, *values.shape[1:])
    return values


def load_pixels(
    dataset: swm.data.HDF5Dataset,
    rows: np.ndarray,
    history_size: int,
    action_block: int,
    transform: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Load and normalize the frames ending at each row, for encoding.

    Args:
        dataset: The offline dataset.
        rows: Row index of the last frame of each window. Shape (B,).
        history_size: h, frames per window (rows near an episode start are padded).
        action_block: Environment steps between frames (5).
        transform: The image transform from `lewm/eval.py` (ImageNet normalize, resize to 224).

    Returns:
        o for each window. Shape (B, h, 3, 224, 224).
    """
    window_rows = history_rows(dataset, rows, history_size, action_block)  # (B, h)
    frames = torch.from_numpy(_read_rows(dataset, "pixels", window_rows))  # (B, h, H, W, 3)
    frames = frames.flatten(0, 1).permute(0, 3, 1, 2)  # (B·h, 3, H, W), uint8
    pixels = torch.stack([transform(frame) for frame in frames])  # as WorldModelPolicy
    pixels = pixels.reshape(*window_rows.shape, *pixels.shape[1:])  # o, (B, h, 3, 224, 224)
    return pixels


def load_action_history(
    dataset: swm.data.HDF5Dataset,
    rows: np.ndarray,
    history_size: int,
    action_block: int,
    action_normalizer: preprocessing.StandardScaler,
) -> torch.Tensor:
    """The z-scored action blocks between the frames `load_pixels` returns: a_{t−h+1:t−1}.

    A block is the `action_block` primitive actions taken from one frame to the next, each
    z-scored, concatenated in time order: the layout `WorldModelPolicy` executes CEM's plans in.
    Where a window repeats its episode's first frame, the block is zero (the mean action).

    Args:
        dataset: The offline dataset.
        rows: Row index of the last frame of each window. Shape (B,).
        history_size: h, frames per window.
        action_block: Environment steps per action block (5).
        action_normalizer: The `action` normalizer from `fit_normalizers`.

    Returns:
        a_{t−h+1:t−1}. Shape (B, h − 1, A), A = action_block × primitive action dim.
    """
    window_rows = history_rows(dataset, rows, history_size, action_block)[:, :-1]  # (B, h − 1)
    step_rows = window_rows[..., None] + np.arange(action_block)  # (B, h − 1, action_block)
    primitive_actions = dataset.get_col_data("action")[step_rows]  # (B, h − 1, block, 2)
    shape = primitive_actions.shape
    flat_actions = primitive_actions.reshape(-1, shape[-1])
    if len(flat_actions) > 0:  # h = 1 has no blocks, and sklearn rejects empty input
        flat_actions = action_normalizer.transform(flat_actions)
    action_blocks = flat_actions.reshape(shape[0], shape[1], shape[2] * shape[3])  # (B, h − 1, A)
    is_padding = window_rows == history_rows(dataset, rows, history_size, action_block)[:, 1:]
    action_blocks[is_padding] = 0.0  # repeated frames: no movement between them
    action_history = torch.as_tensor(action_blocks, dtype=torch.float32)
    return action_history
