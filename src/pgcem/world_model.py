"""The frozen, pretrained LeWM: loading it, encoding observations and rolling out latents.

The checkpoint loads as stable-worldmodel's `LeWM` (a port of `lewm/jepa.py`). Its predictor
conditions on the last h latents and action blocks (docs/algorithms.md §1). Never train it.
"""

from __future__ import annotations

import stable_worldmodel as swm
import torch
from stable_worldmodel.wm import lewm

from pgcem.environments.base import decision_state as base_decision_state


def load_frozen_world_model(checkpoint: str, device: str) -> lewm.LeWM:
    """Load a pretrained LeWM and freeze it.

    Loads with `stable_worldmodel.wm.utils.load_pretrained`, then sets `eval()`,
    `requires_grad_(False)` and `interpolate_pos_encoding = True`, as `lewm/eval.py` does.

    Args:
        checkpoint: Hugging Face name or local path, e.g. `quentinll/lewm-pusht`.
        device: Torch device to move it to.

    Returns:
        The frozen model. Keep its parameters out of every optimizer.
    """
    world_model = swm.wm.utils.load_pretrained(checkpoint)
    world_model = world_model.to(device)
    world_model = world_model.eval()
    world_model.requires_grad_(False)
    world_model.interpolate_pos_encoding = True
    return world_model


def history_size(world_model: lewm.LeWM) -> int:
    """h, the predictor's context length (`num_frames`), as `LeWM.rollout` reads it."""
    predictor_history_size = getattr(world_model.predictor, "num_frames", 3)  # h
    return predictor_history_size


def encode_observations(world_model: lewm.LeWM, pixels: torch.Tensor) -> torch.Tensor:
    """Encode observations into latents: z = projector(ViT(o)).

    Args:
        world_model: The frozen LeWM.
        pixels: o, ImageNet-normalized 224×224 frames. Shape (B, T, 3, 224, 224).

    Returns:
        z for each frame. Shape (B, T, D).
    """
    latents = world_model.encode({"pixels": pixels})["emb"]  # z, (B, T, D)
    return latents


def predict_next_latents(
    world_model: lewm.LeWM,
    latent_history: torch.Tensor,
    action_history: torch.Tensor,
) -> torch.Tensor:
    """One predictor step: ẑ_{t+1} from the last h latents and action blocks.

    Args:
        world_model: The frozen LeWM.
        latent_history: z_{t−h+1:t}. Shape (B, h, D).
        action_history: a_{t−h+1:t}, z-scored action blocks. Shape (B, h, A).

    Returns:
        ẑ_{t+1}. Shape (B, D).
    """
    action_embeddings = world_model.action_encoder(action_history)  # (B, h, A_emb)
    next_latents = world_model.predict(latent_history, action_embeddings)[:, -1]  # ẑ_{t+1}
    return next_latents


def rollout_latents(
    world_model: lewm.LeWM,
    decision_states: base_decision_state.DecisionState,
    planned_actions: torch.Tensor,
) -> torch.Tensor:
    """Roll candidate plans through the predictor: ẑ_{t+1}, ..., ẑ_{t+H}.

    Must match `LeWM.rollout` (autoregressive, history truncated to h) so that critic scoring and
    the baseline cost see the same predicted latents. Like `LeWM.rollout`, the context is the
    decision state's latents (however many it holds) and grows with each prediction up to h.

    Args:
        world_model: The frozen LeWM.
        decision_states: The latent and action histories to start from (batch B).
        planned_actions: a_{t:t+H−1} for each candidate. Shape (B, N, H, A).

    Returns:
        ẑ_{t+1:t+H} for each candidate. Shape (B, N, H, D).
    """
    batch_size, num_samples, horizon, action_dim = planned_actions.shape  # B, N, H, A
    context_size = decision_states.latent_history.shape[1]  # latents known at t
    max_context_size = history_size(world_model)  # h
    latent_history = decision_states.latent_history.repeat_interleave(num_samples, dim=0)
    action_history = decision_states.action_history.repeat_interleave(num_samples, dim=0)
    actions = torch.cat(  # a_{t−h+1:t+H−1}, (B·N, context − 1 + H, A)
        [action_history, planned_actions.reshape(batch_size * num_samples, horizon, action_dim)],
        dim=1,
    )
    latents = list(latent_history.unbind(dim=1))  # z_{t−h+1}, ..., z_t, each (B·N, D)
    for k in range(horizon):
        first = max(0, context_size + k - max_context_size)
        next_latents = predict_next_latents(  # ẑ_{t+k+1}, (B·N, D)
            world_model=world_model,
            latent_history=torch.stack(latents[first:], dim=1),
            action_history=actions[:, first : context_size + k],
        )
        latents.append(next_latents)
    predicted_latents = torch.stack(latents[context_size:], dim=1).reshape(
        batch_size, num_samples, horizon, -1
    )  # ẑ_{t+1:t+H}, (B, N, H, D)
    return predicted_latents
