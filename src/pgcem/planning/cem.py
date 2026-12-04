"""The steps of plain CEM, shared by the baseline and guided planners (docs/algorithms.md §1).

Must match stable-worldmodel's `CEMSolver` 0.1.1 exactly, so the baseline reproduces upstream.
"""

from __future__ import annotations

import torch


def sample_gaussian_candidates(
    action_mean: torch.Tensor,
    action_std: torch.Tensor,
    num_samples: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Gaussian candidate plans around the current CEM distribution (# SAMPLE).

    a⁽ⁿ⁾ = μ + σ ⊙ ε⁽ⁿ⁾, ε⁽ⁿ⁾ ~ N(0, I); a⁽¹⁾ = μ

    Args:
        action_mean: μ. Shape (B, H, A).
        action_std: σ (stable-worldmodel calls it `var`). Shape (B, H, A).
        num_samples: How many candidates to draw.
        generator: Source of ε.

    Returns:
        Candidate plans, the first equal to μ. Shape (B, num_samples, H, A).
    """
    raise NotImplementedError


def select_elites(
    candidates: torch.Tensor,
    scores: torch.Tensor,
    num_elites: int,
    maximize: bool,
) -> torch.Tensor:
    """The K best candidates per environment (# SELECT).

    Args:
        candidates: All candidate plans. Shape (B, N, H, A).
        scores: C (Eq. 1, minimized) or J (Eq. 10, maximized). Shape (B, N).
        num_elites: K.
        maximize: True for J, False for C.

    Returns:
        The elites. Shape (B, K, H, A).
    """
    raise NotImplementedError


def refit_action_distribution(elites: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """New CEM mean and std from the elites (# REFIT, Eq. 2).

    μ ← mean of the K elites, σ ← std of the K elites (per block and action dimension)

    Match upstream: `torch.std` with its default (unbiased) correction.

    Args:
        elites: Shape (B, K, H, A).

    Returns:
        μ and σ, each of shape (B, H, A).
    """
    raise NotImplementedError
