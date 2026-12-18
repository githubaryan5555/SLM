"""
RoPE + YaRN (Rotary Positional Embedding)

INPUT:
    x: [batch, heads, seq_len, head_dim]
    position_offset: Starting position for decoding.
    dim: Rotary embedding dimension.
    original_max_seq_len: Original context length.
    scaling_factor: Context extension multiplier (e.g. 16x).
    base: Rotary frequency base.
    beta_fast, beta_slow: YaRN frequency correction parameters.

OPERATION:
    1. Calculate inverse rotary frequencies.
    2. Apply YaRN frequency interpolation.
    3. Generate positional sine and cosine.
    4. Rotate even/odd dimension pairs.

OUTPUT:
    Position-encoded tensor with the same shape and dtype.

PURPOSE:
    Encode token positions and extend context length using YaRN.
"""

import math
import torch
import torch.nn as nn


class RoPE(nn.Module):
    def __init__(
        self,
        dim,
        original_max_seq_len=256,
        scaling_factor=4.0,
        base=10000.0,
        beta_fast=32,
        beta_slow=1,
    ):
        super().__init__()

        if dim <= 0 or dim % 2:
            raise ValueError("dim must be positive and even.")
        if original_max_seq_len <= 0 or base <= 1:
            raise ValueError("Invalid RoPE configuration.")
        if scaling_factor < 1:
            raise ValueError("scaling_factor must be >= 1.")
        if beta_fast <= 0 or beta_slow <= 0:
            raise ValueError("Beta values must be positive.")

        # Original inverse frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2).float() / dim)
        )

        # YaRN correction range
        def correction(rotations):
            return dim * math.log(
                original_max_seq_len / (rotations * 2 * math.pi)
            ) / (2 * math.log(base))

        low = max(0, math.floor(correction(beta_fast)))
        high = min(dim // 2 - 1, math.ceil(correction(beta_slow)))

        # Blend original and interpolated frequencies
        ramp = (
            torch.arange(dim // 2).float() - low
        ) / max(high - low, 1)

        ramp = ramp.clamp(0, 1)

        inv_freq = (
            inv_freq * (1 - ramp)
            + (inv_freq / scaling_factor) * ramp
        )

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, position_offset=0):

        if position_offset < 0:
            raise ValueError("position_offset must be non-negative.")

        if not x.is_floating_point():
            raise TypeError("Input must be floating-point.")

        if x.size(-1) != self.inv_freq.numel() * 2:
            raise ValueError("Input head dimension does not match RoPE dim.")

        # Generate positional frequencies in FP32
        positions = torch.arange(
            position_offset,
            position_offset + x.size(-2),
            device=x.device,
            dtype=torch.float32,
        )

        freqs = torch.outer(positions, self.inv_freq.float())

        cos = freqs.cos()[None, None]
        sin = freqs.sin()[None, None]

        # Rotate even and odd dimensions
        x1 = x[..., 0::2].float()
        x2 = x[..., 1::2].float()

        out = torch.stack(
            (
                x1 * cos - x2 * sin,
                x1 * sin + x2 * cos,
            ),
            dim=-1,
        ).flatten(-2)

        return out.to(x.dtype)
