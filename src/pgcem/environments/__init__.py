"""Environments, one package each, all following `environments/base/`.

Configs name an environment by its key here (`environment.name: pusht`).
"""

from __future__ import annotations

from pgcem.environments.base import env as base_env
from pgcem.environments.pusht import env as pusht_env

_NAME_TO_ENVIRONMENT = {"pusht": pusht_env.PushTEnvironment}
ENVIRONMENT_NAMES = tuple(_NAME_TO_ENVIRONMENT)  # keys accepted by `make_environment`


def make_environment(name: str) -> base_env.Environment:
    """The environment registered under `name`.

    Args:
        name: A key from `ENVIRONMENT_NAMES`, e.g. `pusht`.

    Returns:
        The environment.

    Raises:
        ValueError: If `name` is not registered.
    """
    if name not in _NAME_TO_ENVIRONMENT:
        raise ValueError(f"Unknown environment {name!r}; expected one of {ENVIRONMENT_NAMES}.")
    environment = _NAME_TO_ENVIRONMENT[name]()
    return environment
