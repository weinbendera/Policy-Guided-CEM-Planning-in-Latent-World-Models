"""The policy every evaluated method runs through: `WorldModelPolicy` plus a frame history.

stable-worldmodel's `World` reports one frame per environment, and upstream's planner starts
from it. An agent conditions on the last h latents one block apart (docs/algorithms.md §2), so
this policy records each environment's frames and executed actions during the episode and, at
each replan, adds `<key>_history` (the last h frames of each `history_key`) and
`action_history` (the h − 1 z-scored action blocks between them) to the info dict. Frames before
the episode's start repeat its first frame and their action blocks are zero, as
`data.load_pixels` and `data.load_action_history` pad dataset windows.
"""

from __future__ import annotations

import collections
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import stable_worldmodel as swm
import torch
from sklearn import preprocessing


class HistoryWorldModelPolicy(swm.policy.WorldModelPolicy):
    """`WorldModelPolicy` that also hands the solver each environment's recent history.

    Args:
        solver: The planner (any stable-worldmodel `Solver`).
        config: The `swm.PlanConfig`.
        process: Normalizers by info key (`data.fit_normalizers`); must include `action`.
        transform: Image transforms by info key (`pixels`, `goal`).
        history_keys: Info keys to keep a history of (`Environment.history_keys`).
        history_size: h, frames per history.
        action_block: Env steps per block: the spacing of history frames.

    Attributes:
        decision_seconds: Wall time of each replanning call divided by the environments it
            planned for: the planning time per decision.
    """

    def __init__(
        self,
        solver: swm.solver.Solver,
        config: swm.PlanConfig,
        process: dict[str, preprocessing.StandardScaler],
        transform: dict[str, Callable[[torch.Tensor], torch.Tensor]],
        history_keys: tuple[str, ...],
        history_size: int,
        action_block: int,
    ) -> None:
        process = dict(process)
        transform = dict(transform)
        for key in history_keys:
            if key in process:
                process[f"{key}_history"] = process[key]
            if key in transform:
                transform[f"{key}_history"] = transform[key]
        super().__init__(solver=solver, config=config, process=process, transform=transform)
        self.history_keys = history_keys
        self.history_size = history_size  # h
        self.action_block = action_block
        self.decision_seconds: list[float] = []
        self._frames: list[dict[str, collections.deque]] = []
        self._actions: list[collections.deque] = []

    def set_env(self, env: Any) -> None:  # noqa: ANN401
        """Configure the solver for the environments and clear every history.

        Args:
            env: The `World`'s environment pool.
        """
        super().set_env(env)
        num_envs = getattr(env, "num_envs", 1)
        max_frames = (self.history_size - 1) * self.action_block + 1
        self._frames = [
            {key: collections.deque(maxlen=max_frames) for key in self.history_keys}
            for _ in range(num_envs)
        ]
        self._actions = [
            collections.deque(maxlen=(self.history_size - 1) * self.action_block)
            for _ in range(num_envs)
        ]

    def _history(self, env_index: int, key: str) -> np.ndarray:
        """The last h frames of one key, one block apart, padded with the episode's first.

        Args:
            env_index: Which environment.
            key: Which info key.

        Returns:
            Frames oldest first. Shape (h, ...).
        """
        frames = self._frames[env_index][key]
        history = []
        for j in range(self.history_size):
            steps_back = (self.history_size - 1 - j) * self.action_block
            history.append(frames[-1 - steps_back] if steps_back < len(frames) else frames[0])
        stacked_history = np.stack(history)
        return stacked_history

    def _action_history(self, env_index: int) -> np.ndarray:
        """The h − 1 z-scored action blocks between the history frames, zero before the start.

        Args:
            env_index: Which environment.

        Returns:
            a_{t−h+1:t−1}. Shape (h − 1, A).
        """
        actions = self._actions[env_index]
        primitive_dim = self.env.single_action_space.shape[-1]
        blocks = []
        for j in range(self.history_size - 1):
            steps_back = (self.history_size - 1 - j) * self.action_block
            if steps_back <= len(actions):
                block = [actions[-steps_back + i] for i in range(self.action_block)]
                blocks.append(np.concatenate(block))
            else:
                blocks.append(np.zeros(self.action_block * primitive_dim, dtype=np.float32))
        block_dim = self.action_block * primitive_dim  # A
        action_history = np.array(blocks, dtype=np.float32).reshape(-1, block_dim)  # h = 1: (0, A)
        return action_history

    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:  # noqa: ANN401
        """Record this step's frames, add the histories when replanning, act, record the action.

        Args:
            info_dict: The `World`'s stacked info dict, shaped (num_envs, 1, ...).
            **kwargs: Passed to `WorldModelPolicy.get_action`.

        Returns:
            The actions in the environment's units. Shape (num_envs, primitive action dim).
        """
        num_envs = self.env.num_envs
        needs_flush = info_dict.get("_needs_flush")
        for env_index in range(num_envs):
            if needs_flush is not None and needs_flush[env_index]:
                for frames in self._frames[env_index].values():
                    frames.clear()
                self._actions[env_index].clear()
            for key in self.history_keys:
                self._frames[env_index][key].append(np.array(info_dict[key][env_index, -1]))

        is_buffer_empty = [len(buffer) == 0 for buffer in self._action_buffer]
        if any(is_buffer_empty):
            info_dict = dict(info_dict)
            for key in self.history_keys:
                info_dict[f"{key}_history"] = np.stack(
                    [self._history(env_index=i, key=key) for i in range(num_envs)]
                )
            info_dict["action_history"] = np.stack(
                [self._action_history(env_index=i) for i in range(num_envs)]
            )

        start_time = time.time()
        actions = super().get_action(info_dict, **kwargs)
        # Environments that planned: their buffer was empty and has been refilled. Finished
        # episodes keep an empty buffer and are not planned for.
        num_planned = sum(
            was_empty and len(buffer) > 0
            for was_empty, buffer in zip(is_buffer_empty, self._action_buffer, strict=True)
        )
        if num_planned > 0:
            self.decision_seconds.append((time.time() - start_time) / num_planned)

        normalized_actions = (
            self.process["action"].transform(actions.reshape(num_envs, -1)).astype(np.float32)
        )  # a, z-scored, (num_envs, primitive action dim)
        for env_index in range(num_envs):
            self._actions[env_index].append(normalized_actions[env_index])
        return actions
