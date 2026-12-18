import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

  
    def forward(self, x):
        # RMS(x) = sqrt(mean(x²) + eps)
        x_fp32 = x.float()

        # Normalize: x / RMS(x)
        x_norm = x_fp32 * torch.rsqrt(
            x_fp32.square().mean(dim=-1, keepdim=True) + self.eps
        )

        # Learnable element-wise scaling
        return x_norm.to(x.dtype) * self.weight
