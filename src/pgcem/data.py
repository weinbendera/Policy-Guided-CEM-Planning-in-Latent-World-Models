"""The offline Push-T dataset: loading it, normalizers, and start states with hindsight goals.

Dataset steps are environment steps; one action block is `action_block` (5) of them. Row k's
`action` is the action applied at frame k (it leads to frame k + 1), as stable-worldmodel
records it. LeWM's frame history is one frame per block: frames r − (h − 1)·5, ..., r − 5, r,
with the action block between consecutive frames (`HDF5Dataset(frameskip=5)` in LeWM training).
"""

from __future__ import annotations

import logging
import pathlib
import time
from collections.abc import Callable

import h5py
import hdf5plugin  # noqa: F401  (registers the codec the Push-T pixels are compressed with)
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from sklearn import preprocessing
from stable_worldmodel.wm import lewm
from torchvision import tv_tensors
from torchvision.transforms import v2 as transforms

from pgcem import world_model as world_model_lib

_logger = logging.getLogger(__name__)


def image_transform(image_size: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """The frame transform of `lewm/eval.py`: to float in [0, 1], ImageNet-normalize, resize.

    Args:
        image_size: The world model's input size (224).

    Returns:
        The transform, for uint8 images of shape (..., 3, H, W).
    """
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=image_size),
        ]
    )
    return transform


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
    dataset_path = pathlib.Path(cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(name, keys_to_cache=list(keys_to_cache), cache_dir=dataset_path)
    return dataset


def episode_column_name(dataset: swm.data.HDF5Dataset) -> str:
    """The dataset's episode-index column, `episode_idx` or `ep_idx` (as `lewm/eval.py`)."""
    column_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    return column_name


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
    normalizers = {}
    for key in keys:
        if key == "pixels":
            continue
        normalizer = preprocessing.StandardScaler()
        column_data = dataset.get_col_data(key)
        column_data = column_data[~np.isnan(column_data).any(axis=1)]
        normalizer.fit(column_data)
        normalizers[key] = normalizer
        if key != "action":
            normalizers[f"goal_{key}"] = normalizer
    return normalizers


def normalized_action_scale(
    dataset: swm.data.HDF5Dataset,
    action_normalizer: preprocessing.StandardScaler,
    quantile: float,
) -> float:
    """c, a quantile of |z-scored action| over the dataset (Eq. 4), to set `policy.action_scale`.

    `quantile` = 1 gives the largest, the spec's c (9.836 on Push-T); 0.99 gives the q99 variant
    (3.011). Measured once per dataset: `c · tanh` then covers that share of the dataset's
    actions, in the space CEM searches.

    Args:
        dataset: The offline dataset.
        action_normalizer: The `action` normalizer from `fit_normalizers`.
        quantile: Which quantile of |z-scored action|, over every row and action dimension.

    Returns:
        c (rows with a NaN left out, as in the fit).
    """
    actions = dataset.get_col_data("action")
    actions = actions[~np.isnan(actions).any(axis=1)]
    action_scale = float(np.quantile(np.abs(action_normalizer.transform(actions)), quantile))  # c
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
    episode_indices = np.unique(dataset.get_col_data(episode_column_name(dataset)))
    num_episodes = len(episode_indices)
    num_validation = int(round(validation_fraction * num_episodes))
    num_test = int(round(test_fraction * num_episodes))
    shuffled = np.random.default_rng(seed).permutation(episode_indices)
    episode_splits = {
        "test": np.sort(shuffled[:num_test]),
        "validation": np.sort(shuffled[num_test : num_test + num_validation]),
        "train": np.sort(shuffled[num_test + num_validation :]),
    }
    return episode_splits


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
    episode's end, uniformly over those rows.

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
    episode_lengths = dataset.lengths[episode_indices]
    episode_offsets = dataset.offsets[episode_indices]
    goal_offset_steps = rng.integers(  # Δ, (num_samples,)
        min_goal_offset_steps, max_goal_offset_steps + 1, size=num_samples
    )
    start_rows = np.empty(num_samples, dtype=np.int64)
    for offset_steps in np.unique(goal_offset_steps):
        sample_mask = goal_offset_steps == offset_steps
        num_valid_starts = np.clip(episode_lengths - offset_steps, 0, None)  # per episode
        chosen = rng.choice(
            len(episode_indices),
            size=int(sample_mask.sum()),
            p=num_valid_starts / num_valid_starts.sum(),
        )
        start_steps = rng.integers(0, num_valid_starts[chosen])
        start_rows[sample_mask] = episode_offsets[chosen] + start_steps
    goal_rows = start_rows + goal_offset_steps
    return start_rows, goal_rows


def history_rows(
    dataset: swm.data.HDF5Dataset, rows: np.ndarray, history_size: int, action_block: int
) -> tuple[np.ndarray, np.ndarray]:
    """The frame rows of each window and which of them fall inside the window's episode.

    Args:
        dataset: The offline dataset.
        rows: Row of the last frame of each window. Shape (B,).
        history_size: h.
        action_block: Env steps per block, the spacing between history frames.

    Returns:
        Frame rows r − (h − 1 − j)·action_block clamped to the episode's first row, and whether
        each was inside the episode before clamping. Each of shape (B, h).
    """
    episode_positions = np.searchsorted(dataset.offsets, rows, side="right") - 1
    episode_first_rows = dataset.offsets[episode_positions]  # (B,)
    steps_back = action_block * np.arange(history_size - 1, -1, -1)  # (h,)
    frame_rows = rows[:, None] - steps_back[None, :]  # (B, h)
    is_inside_episode = frame_rows >= episode_first_rows[:, None]
    frame_rows = np.maximum(frame_rows, episode_first_rows[:, None])
    return frame_rows, is_inside_episode


def load_pixels(
    dataset: swm.data.HDF5Dataset,
    rows: np.ndarray,
    history_size: int,
    action_block: int,
    transform: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Load and normalize the frames ending at each row, for encoding.

    Frames are one block apart, as LeWM's predictor sees them. Frames before the episode's
    start repeat its first frame.

    Args:
        dataset: The offline dataset.
        rows: Row index of the last frame of each window. Shape (B,).
        history_size: h, frames per window (rows near an episode start are padded).
        action_block: Env steps between consecutive frames of a window.
        transform: The image transform from `lewm/eval.py` (ImageNet normalize, resize to 224).

    Returns:
        o for each window. Shape (B, h, 3, 224, 224).
    """
    frame_rows, _ = history_rows(
        dataset=dataset, rows=rows, history_size=history_size, action_block=action_block
    )
    unique_rows, inverse = np.unique(frame_rows.reshape(-1), return_inverse=True)
    frames = dataset.get_row_data(unique_rows.tolist())["pixels"]  # (U, H, W, C), uint8
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2)  # (U, C, H, W)
    frames = transform(tv_tensors.Image(frames)).as_subclass(torch.Tensor)
    pixels = frames[torch.from_numpy(inverse)].reshape(
        len(rows), history_size, *frames.shape[1:]
    )  # o, (B, h, 3, 224, 224)
    return pixels


def load_action_history(
    dataset: swm.data.HDF5Dataset,
    rows: np.ndarray,
    history_size: int,
    action_block: int,
    action_normalizer: preprocessing.StandardScaler,
) -> torch.Tensor:
    """The z-scored action blocks between the frames of each window from `load_pixels`.

    Block j holds the actions applied at frames r − (h − 1 − j)·action_block onward, the ones
    that lead to the window's next frame. Blocks that start before the episode's first frame
    are zero (the mean action), matching the repeated first frame.

    Args:
        dataset: The offline dataset; its `action` column must be cached.
        rows: Row of the last frame of each window. Shape (B,).
        history_size: h.
        action_block: Env steps per block.
        action_normalizer: The `action` normalizer from `fit_normalizers`.

    Returns:
        a_{t−h+1:t−1}, z-scored action blocks. Shape (B, h − 1, A).
    """
    frame_rows, is_inside_episode = history_rows(
        dataset=dataset, rows=rows, history_size=history_size, action_block=action_block
    )
    block_start_rows = frame_rows[:, :-1]  # (B, h − 1)
    action_rows = block_start_rows[..., None] + np.arange(action_block)  # (B, h − 1, block)
    primitive_actions = dataset.get_col_data("action")[action_rows]  # (B, h − 1, block, 2)
    primitive_dim = primitive_actions.shape[-1]
    normalized_actions = primitive_actions.reshape(-1, primitive_dim)
    if len(normalized_actions) > 0:  # h = 1 has no blocks, and sklearn rejects empty input
        normalized_actions = action_normalizer.transform(normalized_actions)
    normalized_actions = normalized_actions.reshape(primitive_actions.shape)
    normalized_actions[~is_inside_episode[:, :-1]] = 0.0
    action_history = torch.from_numpy(
        normalized_actions.reshape(len(rows), history_size - 1, action_block * primitive_dim)
    ).float()  # a_{t−h+1:t−1}, (B, h − 1, A)
    return action_history


class _FrameChunks(torch.utils.data.Dataset):
    """Consecutive chunks of an HDF5 file's `pixels`, read by DataLoader workers.

    Args:
        h5_path: The dataset file.
        chunk_size: Frames per item, a multiple of the file's chunking (100).
    """

    def __init__(self, h5_path: pathlib.Path, chunk_size: int) -> None:
        self.h5_path = h5_path
        self.chunk_size = chunk_size
        with h5py.File(h5_path, "r") as h5_file:
            self.num_frames = h5_file["pixels"].shape[0]
        self._h5_file: h5py.File | None = None

    def __len__(self) -> int:
        """Number of chunks."""
        num_chunks = (self.num_frames + self.chunk_size - 1) // self.chunk_size
        return num_chunks

    def __getitem__(self, index: int) -> torch.Tensor:
        """Frames of one chunk as uint8, shape (chunk, 3, H, W).

        Args:
            index: Chunk index.
        """
        if self._h5_file is None:
            self._h5_file = h5py.File(self.h5_path, "r", rdcc_nbytes=64 * 1024 * 1024)
        start = index * self.chunk_size
        frames = self._h5_file["pixels"][start : start + self.chunk_size]
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)
        return frames


def _check_frame_latents(
    frame_latents: torch.Tensor,
    h5_path: pathlib.Path,
    world_model: lewm.LeWM,
    transform: Callable[[torch.Tensor], torch.Tensor],
    num_check_frames: int,
    check_tolerance: float,
    cache_path: pathlib.Path,
    device: str,
) -> None:
    """Re-encode evenly spaced frames and compare them with the cache, as the cache encodes them.

    Args:
        frame_latents: The loaded cache. Shape (num_rows, D).
        h5_path: The dataset file.
        world_model: The frozen LeWM.
        transform: The image transform the cache is meant to use.
        num_check_frames: How many frames to re-encode.
        check_tolerance: Largest allowed ‖z_cached − z‖² / ‖z‖².
        cache_path: The cache file, named in the error.
        device: Where encoding runs.

    Raises:
        ValueError: If the cache has the wrong length or a checked frame differs.
    """
    with h5py.File(h5_path, "r") as h5_file:
        num_rows = h5_file["pixels"].shape[0]
        if len(frame_latents) != num_rows:
            raise ValueError(
                f"{cache_path} holds {len(frame_latents)} latents for {num_rows} frames: delete it"
                " to re-encode."
            )
        rows = np.unique(np.linspace(0, num_rows - 1, num_check_frames).astype(np.int64))
        frames = torch.from_numpy(h5_file["pixels"][rows]).permute(0, 3, 1, 2)
    with torch.inference_mode():
        pixels = transform(tv_tensors.Image(frames.to(device))).as_subclass(torch.Tensor)
        latents = (
            world_model_lib.encode_observations(  # z, (num_check_frames, D)
                world_model=world_model, pixels=pixels.unsqueeze(1)
            )[:, 0]
            .float()
            .cpu()
        )
    cached_latents = frame_latents[torch.from_numpy(rows)]  # (num_check_frames, D)
    relative_errors = (cached_latents - latents).square().sum(dim=-1) / latents.square().sum(
        dim=-1
    )  # ‖z_cached − z‖² / ‖z‖², (num_check_frames,)
    largest_error = float(relative_errors.max())
    if largest_error > check_tolerance:
        raise ValueError(
            f"{cache_path} does not match the dataset and the current encoder and transform"
            f" (relative error {largest_error:.2e} > {check_tolerance:.0e}):"
            " delete it to re-encode."
        )
    _logger.info(
        "Checked the frame latents on %d frames (largest relative error %.1e).",
        len(rows),
        largest_error,
    )


def load_or_encode_frame_latents(
    dataset: swm.data.HDF5Dataset,
    world_model: lewm.LeWM,
    image_size: int,
    cache_path: pathlib.Path,
    batch_size: int,
    num_workers: int,
    num_check_frames: int,
    check_tolerance: float,
    device: str,
) -> torch.Tensor:
    """Latents z of every dataset frame, encoded once by the frozen encoder, cached on disk.

    Random frame reads cost about 0.1 s each (every read decompresses a 100-frame chunk), so
    imagination encodes no frames itself: it indexes this table. The encoder is frozen and in
    eval mode, so the cached z equals encoding the same frames on the fly.

    A loaded cache is checked first: `num_check_frames` evenly spaced frames are re-encoded from
    the dataset and compared with their cached z, so a cache made by another encoder, image
    transform or dataset fails loudly instead of training on stale latents.

    Args:
        dataset: The offline dataset.
        world_model: The frozen LeWM.
        image_size: The world model's input size (224).
        cache_path: The `.npy` file to read, or to write on the first call.
        batch_size: Frames encoded per forward pass.
        num_workers: DataLoader workers decompressing chunks.
        num_check_frames: Frames re-encoded to check a loaded cache.
        check_tolerance: Largest allowed ‖z_cached − z‖² / ‖z‖² over the checked frames.
        device: Where encoding runs.

    Returns:
        z for each dataset row, on the CPU. Shape (num_rows, D).

    Raises:
        ValueError: If the cache doesn't match the dataset and the current encoder and transform.
    """
    transform = image_transform(image_size)
    if cache_path.exists():
        frame_latents = torch.from_numpy(np.load(cache_path))
        _logger.info("Loaded frame latents %s from %s.", tuple(frame_latents.shape), cache_path)
        _check_frame_latents(
            frame_latents=frame_latents,
            h5_path=pathlib.Path(dataset.h5_path),
            world_model=world_model,
            transform=transform,
            num_check_frames=num_check_frames,
            check_tolerance=check_tolerance,
            cache_path=cache_path,
            device=device,
        )
        return frame_latents
    loader = torch.utils.data.DataLoader(
        _FrameChunks(h5_path=pathlib.Path(dataset.h5_path), chunk_size=batch_size),
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
    )
    latent_chunks = []
    start_time = time.time()
    with torch.inference_mode():
        for chunk_index, frames in enumerate(loader):
            pixels = transform(tv_tensors.Image(frames.to(device))).as_subclass(torch.Tensor)
            latents = world_model_lib.encode_observations(  # z, (chunk, D)
                world_model=world_model, pixels=pixels.unsqueeze(1)
            )[:, 0]
            latent_chunks.append(latents.float().cpu())
            if chunk_index % 200 == 0:
                _logger.info(
                    "Encoded %d / %d chunks (%.0f s).",
                    chunk_index + 1,
                    len(loader),
                    time.time() - start_time,
                )
    frame_latents = torch.cat(latent_chunks)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_suffix(".partial.npy")
    np.save(temporary_path, frame_latents.numpy())
    temporary_path.rename(cache_path)
    _logger.info("Encoded %d frames in %.0f s.", len(frame_latents), time.time() - start_time)
    return frame_latents
