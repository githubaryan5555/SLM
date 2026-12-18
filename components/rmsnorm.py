
"""
RMSNorm (Root Mean Square Normalization)

INPUT:
    Tensor x of shape (..., dim), any floating dtype.

OPERATION:
    1. Convert x to FP32 for stable calculations.
    2. Calculate RMS = sqrt(mean(x²) + eps).
    3. Normalize x: x / RMS.
    4. Multiply by learnable weight γ.

OUTPUT:
    Normalized tensor with FP32 output.

FORMULA:
    y = (x / sqrt(mean(x²) + eps)) * γ

PURPOSE:
    Stabilizes activation magnitudes without mean subtraction.
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_fp32 = x.float()
        x_norm = x_fp32 * torch.rsqrt(
            x_fp32.square().mean(dim=-1, keepdim=True) + self.eps
        )
        return x_norm.to(x.dtype) * self.weight
