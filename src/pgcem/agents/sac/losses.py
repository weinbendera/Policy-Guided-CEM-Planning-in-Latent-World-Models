"""SAC losses for the goal-conditioned agent (docs/algorithms.md §2, Eqs. 5–8).

(SAC; Haarnoja et al., 2018.) Each loss is a plain function: every input is an argument, so the
update step in `agents/sac/agent.py` shows everything a loss uses.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def critic_targets(
    rewards: torch.Tensor,
    next_min_target_q_values: torch.Tensor,
    next_log_probabilities: torch.Tensor,
    discount: float,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Soft Bellman target for both critics (Eq. 5).

    y = r_t + γ (min_i Q̄_i(z_{t+1}, a′, z_g) − α log π_φ(a′ | z_{t+1}, z_g)),
    a′ ~ π_φ(· | z_{t+1}, z_g)

    Computed without gradients. Imagined episodes have a fixed length and never terminate, so
    there is no termination mask.

    Args:
        rewards: r_t. Shape (B,).
        next_min_target_q_values: min_i Q̄_i(z_{t+1}, a′, z_g). Shape (B,).
        next_log_probabilities: log π_φ(a′ | z_{t+1}, z_g). Shape (B,).
        discount: γ, per action block.
        temperature: α, a scalar tensor.

    Returns:
        y, the critic target. Shape (B,).
    """
    soft_next_values = next_min_target_q_values - temperature * next_log_probabilities  # (B,)
    critic_targets = rewards + discount * soft_next_values  # y, (B,)
    return critic_targets


def critic_loss(
    q_values_1: torch.Tensor,
    q_values_2: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Twin-critic regression loss (Eq. 6).

    L_Q = E[Σ_i (Q_i(z_t, a_t, z_g) − y)²]

    Args:
        q_values_1: Q₁(z_t, a_t, z_g) for replayed transitions. Shape (B,).
        q_values_2: Q₂(z_t, a_t, z_g). Shape (B,).
        targets: y from `critic_targets`, detached. Shape (B,).

    Returns:
        L_Q, a scalar.
    """
    squared_errors = F.mse_loss(q_values_1, targets, reduction="none") + F.mse_loss(
        q_values_2, targets, reduction="none"
    )  # Σ_i (Q_i − y)², (B,)
    critic_loss = squared_errors.mean()  # L_Q
    return critic_loss


def actor_loss(
    log_probabilities: torch.Tensor,
    min_q_values: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Policy loss (Eq. 7).

    L_π = E[α log π_φ(ã | z_t, z_g) − min_i Q_i(z_t, ã, z_g)], ã ~ π_φ(· | z_t, z_g) (Eq. 4)

    Args:
        log_probabilities: log π_φ(ã | z_t, z_g) for reparameterized samples ã. Shape (B,).
        min_q_values: min_i Q_i(z_t, ã, z_g), with gradients flowing into ã only. Shape (B,).
        temperature: α, detached. A scalar tensor.

    Returns:
        L_π, a scalar.
    """
    actor_loss = (temperature * log_probabilities - min_q_values).mean()  # L_π
    return actor_loss


def temperature_loss(
    log_temperature: torch.Tensor,
    log_probabilities: torch.Tensor,
    target_entropy: float,
) -> torch.Tensor:
    """Entropy-temperature loss (Eq. 8), which tunes α toward the target entropy ℋ̄ = −A.

    L_α = E[−α (log π_φ(ã | z_t, z_g) + ℋ̄)]

    Optimizing log α instead of α keeps α positive; the spec writes α, so mark that choice with
    a `# DEVIATION:` comment.

    Args:
        log_temperature: log α, the learnable parameter. A scalar tensor.
        log_probabilities: log π_φ(ã | z_t, z_g), detached. Shape (B,).
        target_entropy: ℋ̄.

    Returns:
        L_α, a scalar.
    """
    # DEVIATION: the learnable parameter is log α, not α; α = exp(log α) stays positive.
    temperature = log_temperature.exp()  # α
    temperature_loss = (-temperature * (log_probabilities + target_entropy)).mean()  # L_α
    return temperature_loss
