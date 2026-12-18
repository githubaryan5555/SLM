"""
RoPE (Rotary Positional Embedding)

INPUT:
    x: Tensor [batch, heads, seq_len, head_dim]
    Position offset for autoregressive decoding.

OPERATION:
    1. Calculate rotary frequencies.
    2. Apply YaRN frequency interpolation.
    3. Calculate sine and cosine.
    4. Rotate pairs of dimensions.
    5. Apply attention scaling.

OUTPUT:
    Position-encoded tensor with the same shape and dtype as x.

FORMULA:
    [x1*cos - x2*sin, x1*sin + x2*cos]

PURPOSE:
    Encodes token positions through rotations.
    YaRN extends the usable context length.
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
    ):
        super().__init__()

        self.dim = dim

        # Original rotary frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2).float() / dim)
        )

        # YaRN frequency interpolation
        def correction(rotations):
            return dim * math.log(
                original_max_seq_len / (rotations * 2 * math.pi)
            ) / (2 * math.log(base))

        low = max(0, math.floor(correction(32)))
        high = min(dim // 2 - 1, math.ceil(correction(1)))

        ramp = (
            torch.arange(dim // 2).float() - low
        ) / max(high - low, 1)

        ramp = ramp.clamp(0, 1)

        # Blend interpolated and original frequencies
        smooth = 1.0 - ramp
        inv_freq = inv_freq / scaling_factor * (1 - smooth) + inv_freq * smooth

        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # YaRN attention scaling
        self.attn_scale = 1.0 + 0.1 * math.log(scaling_factor)

    def forward(self, x, position_offset=0):
        seq_len = x.size(-2)

        # Position frequencies
        pos = torch.arange(
            position_offset,
            position_offset + seq_len,
            device=x.device,
            dtype=torch.float32,
        )

        freqs = torch.outer(pos, self.inv_freq.float())
        cos = (freqs.cos() * self.attn_scale)[None, None]
        sin = (freqs.sin() * self.attn_scale)[None, None]

        # Rotate even and odd dimensions
        x1 = x[..., 0::2].float()
        x2 = x[..., 1::2].float()

        out = torch.stack(
            (x1 * cos - x2 * sin,
             x1 * sin + x2 * cos),
            dim=-1,
        ).flatten(-2)

        return out.to(x.dtype)
