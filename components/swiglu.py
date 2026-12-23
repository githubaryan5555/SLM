
"""
SwiGLU Feed-Forward Network
===========================

A gated MLP component using the SwiGLU activation.

INPUT:
    x: [batch, seq_len, dim]

OPERATION:
    1. gate_proj: Projects input into the gating branch.
    2. up_proj: Projects input into the value branch.
    3. SiLU: Applies the sigmoid-weighted linear activation.
    4. Element-wise multiplication: Combines both branches.
    5. down_proj: Projects the hidden representation back to dim.

FORMULA:
    SwiGLU(x) = W_down(SiLU(W_gate(x)) * W_up(x))

OUTPUT:
    [batch, seq_len, dim]

FEATURES:
    - Separate gate and up projections.
    - No projection biases by default.
    - Supports configurable device and dtype.
    - Compatible with FP16 AMP and torch.compile.
    - Suitable for dense FFNs and individual MoE experts.

NOTE:
    Model parameters remain FP32 when using AMP normally.
    Autocast handles lower-precision computation automatically.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """
    SwiGLU feed-forward network.

    Args:
        dim: Input and output embedding dimension.
        hidden_dim: Intermediate hidden dimension.
        bias: Whether to use biases in linear projections.
        device: Optional device for parameter initialization.
        dtype: Optional parameter dtype.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        bias: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()

        factory_kwargs = {
            "device": device,
            "dtype": dtype,
        }

        # Gating projection
        self.gate_proj = nn.Linear(
            dim,
            hidden_dim,
            bias=bias,
            **factory_kwargs,
        )

        # Value projection
        self.up_proj = nn.Linear(
            dim,
            hidden_dim,
            bias=bias,
            **factory_kwargs,
        )

        # Output projection
        self.down_proj = nn.Linear(
            hidden_dim,
            dim,
            bias=bias,
            **factory_kwargs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, seq_len, dim].

        Returns:
            Output tensor [batch, seq_len, dim].
        """

        # Independent gate and value projections
        gate = self.gate_proj(x)
        up = self.up_proj(x)

        # SiLU gating followed by element-wise multiplication
        hidden = F.silu(gate) * up

        # Project back to the original embedding dimension
        return self.down_proj(hidden)
