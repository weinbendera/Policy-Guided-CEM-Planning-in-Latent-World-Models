"""Environments, one package each, all following `environments/base/`.

Configs name an environment by its key here (`environment.name: pusht`).
"""

from __future__ import annotations

from pgcem.environments.base import env as base_env

ENVIRONMENT_NAMES = ("pusht",)  # keys accepted by `make_environment`


def make_environment(name: str) -> base_env.Environment:
    """The environment registered under `name`.

    Args:
        name: A key from `ENVIRONMENT_NAMES`, e.g. `pusht`.

    Returns:
        The environment.
    """
    raise NotImplementedError
