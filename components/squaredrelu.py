
import torch
import torch.nn as nn
import torch.nn.functional as F


class SquaredReLU(nn.Module):
    """
    Squared ReLU feed-forward network.

    FFN(x) = W_down(ReLU(W_up(x))²)

    Uses two linear projections instead of SwiGLU's three.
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

        self.up_proj = nn.Linear(
            dim,
            hidden_dim,
            bias=bias,
            device=device,
            dtype=dtype,
        )

        self.down_proj = nn.Linear(
            hidden_dim,
            dim,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up_proj(x)
        x = F.relu(x)
        x = x.square()
        x = self.down_proj(x)
        return x
