import torch
import torch.nn as nn
import torch.nn.functional as F

class SquaredReLU(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        bias: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.up_proj = nn.Linear(dim, hidden_dim, bias=bias, device=device, dtype=dtype)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=bias, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up_proj(x)
        h = F.relu(h)
        
        # CRITICAL FIX: Square in FP32 to prevent float16 underflow/overflow
        h_sq = h.float().square()
        
        # Cast back to original dtype so down_proj matches autocast expectations
        return self.down_proj(h_sq.to(x.dtype))
