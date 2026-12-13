"""The frozen, pretrained LeWM: loading it, encoding observations and rolling out latents.

The checkpoint loads as stable-worldmodel's `LeWM` (a port of `lewm/jepa.py`). Its predictor
conditions on the last h latents and action blocks (docs/algorithms.md §1). Never train it.
"""

from __future__ import annotations

from collections.abc import Callable

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from stable_worldmodel.wm import lewm
from torchvision.transforms import v2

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


def make_image_transform(image_size: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """The frame preprocessing LeWM was trained with (`img_transform` in `lewm/eval.py`).

    Converts a uint8 image to float in [0, 1], normalizes it with ImageNet statistics, and
    resizes it to the encoder's input size.

    Args:
        image_size: The ViT input size, 224.

    Returns:
        A transform from a (3, H, W) uint8 image to a (3, image_size, image_size) float tensor.
    """
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(**spt.data.dataset_stats.ImageNet),
            v2.Resize(size=image_size),
        ]
    )
    return transform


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
    action_embeddings = world_model.action_encoder(action_history)  # (B, h, action embedding)
    predicted_latents = world_model.predict(latent_history, action_embeddings)  # (B, h, D)
    next_latents = predicted_latents[:, -1]  # ẑ_{t+1}, (B, D)
    return next_latents


def rollout_latents(
    world_model: lewm.LeWM,
    decision_states: base_decision_state.DecisionState,
    planned_actions: torch.Tensor,
) -> torch.Tensor:
    """Roll candidate plans through the predictor: ẑ_{t+1}, ..., ẑ_{t+H}.

    Must match `LeWM.rollout` (autoregressive, history truncated to h) so that critic scoring and
    the baseline cost see the same predicted latents.

    Args:
        world_model: The frozen LeWM.
        decision_states: The latent and action histories to start from (batch B).
        planned_actions: a_{t:t+H−1} for each candidate. Shape (B, N, H, A).

    Returns:
        ẑ_{t+1:t+H} for each candidate. Shape (B, N, H, D).
    """
    batch_size, num_candidates, horizon, action_dim = planned_actions.shape  # B, N, H, A
    latent_history = decision_states.latent_history  # z_{t−h+1:t}, (B, h, D)
    context_size = latent_history.shape[1]  # h at this decision
    max_history_size = world_model.predictor.num_frames  # the predictor's context, as rollout

    # Flatten candidates into the batch, prepend each environment's past action blocks.
    latents = latent_history.unsqueeze(1).expand(-1, num_candidates, -1, -1)
    latents = latents.reshape(batch_size * num_candidates, context_size, -1)  # (BN, h, D)
    past_actions = decision_states.action_history.unsqueeze(1).expand(
        -1, num_candidates, -1, -1
    )  # a_{t−h+1:t−1}, (B, N, h − 1, A)
    actions = torch.cat([past_actions, planned_actions], dim=2)  # (B, N, h − 1 + H, A)
    actions = actions.reshape(batch_size * num_candidates, -1, action_dim)
    action_embeddings = world_model.action_encoder(actions)  # one per block, as rollout

    latent_sequence = list(latents.unbind(dim=1))  # z_{t−h+1}, ..., z_t; then predictions
    for k in range(horizon):
        first = max(0, context_size + k - max_history_size)  # truncate to the predictor's context
        window = torch.stack(latent_sequence[first:], dim=1)
        window_actions = action_embeddings[:, first : context_size + k]
        latent_sequence.append(world_model.predict(window, window_actions)[:, -1])

    predicted_latents = torch.stack(latent_sequence[context_size:], dim=1)  # (BN, H, D)
    predicted_latents = predicted_latents.reshape(batch_size, num_candidates, horizon, -1)
    return predicted_latents
