"""Decision states at evaluation, from the info dict `WorldModelPolicy` passes its solver.

Every solver that consults an agent builds its decision states here. The `World` gives one frame
per environment, so agents act on h = 1 ("State for SAC" in docs/algorithms.md); a history
longer than that would be built here.
"""

from __future__ import annotations

import torch
from stable_worldmodel.wm import lewm

from pgcem.environments.base import decision_state as base_decision_state
from pgcem.environments.base import env as base_env


def decision_states_from_info(
    world_model: lewm.LeWM,
    environment: base_env.Environment,
    info: dict,
    history_size: int,
    action_dim: int,
    device: str,
) -> base_decision_state.DecisionState:
    """Encode each environment's frames and goal into the decision state an agent acts on.

    stable-worldmodel 0.1.1's `World` gives one frame per environment and no executed actions,
    so only h = 1 can be built from it, the h agents train with ("State for SAC" in
    docs/algorithms.md). Any other h raises.

    Args:
        world_model: The frozen LeWM.
        environment: The task, which wraps the info dict and encodes it.
        info: The batched info dict, already normalized and transformed by the policy.
        history_size: h, the latents per decision state the agent was trained on.
        action_dim: A.
        device: Where the world model runs.

    Returns:
        The decision states (batch B, the info's environments).

    Raises:
        ValueError: If the info's frame count differs from h.
        NotImplementedError: For more than one frame: the info holds no executed action blocks.
    """
    dtype = next(world_model.parameters()).dtype
    tensor_infos = {
        key: value.to(device=device, dtype=dtype)
        if torch.is_tensor(value) and value.is_floating_point()
        else value
        for key, value in info.items()
    }
    num_envs, num_frames = tensor_infos["pixels"].shape[:2]  # every task's info has pixels
    if num_frames != history_size:
        raise ValueError(
            f"The agent needs h = {history_size} frames, the World gives {num_frames}: "
            "see 'State for SAC' in docs/algorithms.md."
        )
    if num_frames > 1:
        raise NotImplementedError("The info holds no executed action blocks to go with frames.")
    observation = environment.observation_from_info(tensor_infos)
    action_history = torch.zeros(
        num_envs, num_frames - 1, action_dim, device=device, dtype=dtype
    )  # a_{t−h+1:t−1}, (B, 0, A)
    decision_states = environment.decision_state(
        world_model=world_model,
        observation=observation,
        action_history=action_history,
    )
    return decision_states
