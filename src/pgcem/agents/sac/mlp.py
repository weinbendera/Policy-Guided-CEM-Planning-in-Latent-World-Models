"""The fully connected network SAC's policy and critics are built from (SAC Table 1: ReLU)."""

from __future__ import annotations

from torch import nn


def make_mlp(
    input_dim: int, hidden_dim: int, num_hidden_layers: int, output_dim: int
) -> nn.Sequential:
    """A ReLU MLP: `num_hidden_layers` hidden layers of width `hidden_dim`, then a linear output.

    Args:
        input_dim: Input width.
        hidden_dim: Width of each hidden layer.
        num_hidden_layers: Hidden layers.
        output_dim: Output width.

    Returns:
        The network.
    """
    layers: list[nn.Module] = []
    layer_input_dim = input_dim
    for _ in range(num_hidden_layers):
        layers.extend([nn.Linear(layer_input_dim, hidden_dim), nn.ReLU()])
        layer_input_dim = hidden_dim
    layers.append(nn.Linear(layer_input_dim, output_dim))
    network = nn.Sequential(*layers)
    return network
