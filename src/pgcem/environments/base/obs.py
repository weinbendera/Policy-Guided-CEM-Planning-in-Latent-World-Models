"""The observation contract: what an environment reports at one step."""

from __future__ import annotations

import abc
from typing import Any


class Observation(abc.ABC):
    """What the environment reports at one step, batched over environments."""

    @classmethod
    @abc.abstractmethod
    def from_info(cls, info: dict[str, Any]) -> Observation:
        """Build from the info dict stable-worldmodel passes to policies.

        Args:
            info: The batched info dict (`pixels`, `goal`, and env-specific keys).

        Returns:
            The observation.
        """
