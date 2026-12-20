"""
attention.py
================================================================

Grouped Query Attention (GQA) + Scaled Dot Product Attention
using PyTorch native SDPA.

COMPONENTS:
    - Q/K/V linear projections
    - External RoPE + YaRN from rope.py
    - Grouped Query Attention
    - PyTorch scaled_dot_product_attention
    - Output projection

ARCHITECTURE:

    Input [B, T, n_embd]
              |
        Q / K / V projections
              |
        Reshape attention heads
              |
        Apply external RoPE to Q and K
              |
        Grouped Query Attention
              |
        PyTorch SDPA
              |
        Merge query heads
              |
        Output projection
              |
        Output [B, T, n_embd]


INPUT:
    x:
        [batch, seq_len, n_embd]

    position_offset:
        Starting position for RoPE.
        Default: 0.

    is_causal:
        Whether to apply causal attention.
        Default: True.

CONFIGURATION:
    n_embd:
        Transformer embedding dimension.

    n_head:
        Number of query heads.

    n_kv_head:
        Number of key/value heads.

    rope:
        External RoPE module from rope.py.

    dropout:
        Attention and residual dropout probability.

    bias:
        Enable or disable projection biases.


GQA EXAMPLE:
    n_embd  = 512
    n_head  = 8
    n_kv_head = 2

    head_dim = 64
    groups   = 4

    Each KV head serves 4 query heads.


IMPORTANT:
    - RoPE is applied to Q and K only.
    - RoPE must have dim == head_dim.
    - GQA is handled by SDPA using enable_gqa=True.
    - No manually repeated K/V heads.
    - No custom CUDA or Triton kernels.
    - This implementation handles full-sequence attention.
    - KV-cache decoding is not implemented here.

================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        n_kv_head: int,
        rope: nn.Module,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()

        # ----------------------------------------------------
        # Configuration validation
        # ----------------------------------------------------

        if not isinstance(n_embd, int) or isinstance(n_embd, bool):
            raise TypeError("n_embd must be an integer.")

        if not isinstance(n_head, int) or isinstance(n_head, bool):
            raise TypeError("n_head must be an integer.")

        if not isinstance(n_kv_head, int) or isinstance(n_kv_head, bool):
            raise TypeError("n_kv_head must be an integer.")

        if n_embd <= 0:
            raise ValueError("n_embd must be positive.")

        if n_head <= 0:
            raise ValueError("n_head must be positive.")

        if n_kv_head <= 0:
            raise ValueError("n_kv_head must be positive.")

        if n_embd % n_head != 0:
            raise ValueError(
                "n_embd must be divisible by n_head."
            )

        if n_head % n_kv_head != 0:
            raise ValueError(
                "n_head must be divisible by n_kv_head."
            )

        if not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be numeric.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "dropout must be in the range [0, 1)."
            )

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        if not isinstance(rope, nn.Module):
            raise TypeError("rope must be a PyTorch nn.Module.")

        # ----------------------------------------------------
        # Store configuration
        # ----------------------------------------------------

        self.n_embd = n_embd
        self.n_head = n_head
        self.n_kv_head = n_kv_head

        self.head_dim = n_embd // n_head
        self.groups = n_head // n_kv_head

        self.dropout = float(dropout)

        self.rope = rope

        # ----------------------------------------------------
        # Validate external RoPE configuration
        #
        # Your RoPE exposes inv_freq with shape [dim // 2].
        # Its rotary dimension must match the attention
        # head dimension.
        # ----------------------------------------------------

        if not hasattr(rope, "inv_freq"):
            raise ValueError(
                "RoPE must expose an inv_freq buffer."
            )

        if rope.inv_freq.numel() * 2 != self.head_dim:
            raise ValueError(
                f"RoPE dimension must equal head_dim "
                f"({self.head_dim}), but got "
                f"{rope.inv_freq.numel() * 2}."
            )

        # ----------------------------------------------------
        # Q / K / V projections
        # ----------------------------------------------------

        self.q_proj = nn.Linear(
            n_embd,
            n_head * self.head_dim,
            bias=bias,
        )

        self.k_proj = nn.Linear(
            n_embd,
            n_kv_head * self.head_dim,
            bias=bias,
        )

        self.v_proj = nn.Linear(
            n_embd,
            n_kv_head * self.head_dim,
            bias=bias,
        )

        # ----------------------------------------------------
        # Attention output projection
        # ----------------------------------------------------

        self.o_proj = nn.Linear(
            n_embd,
            n_embd,
            bias=bias,
        )

        # Residual-path dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0,
        is_causal: bool = True,
    ) -> torch.Tensor:

        # ----------------------------------------------------
        # Input validation
        # ----------------------------------------------------

        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                f"Expected x with 3 dimensions [B, T, C], "
                f"got {x.ndim}."
            )

        if not x.is_floating_point():
            raise TypeError(
                "Input x must have a floating-point dtype."
            )

        if x.size(-1) != self.n_embd:
            raise ValueError(
                f"Expected embedding dimension {self.n_embd}, "
                f"got {x.size(-1)}."
            )

        if x.size(0) <= 0 or x.size(1) <= 0:
            raise ValueError(
                "Batch size and sequence length must be positive."
            )

        if not isinstance(position_offset, int) or isinstance(
            position_offset, bool
        ):
            raise TypeError(
                "position_offset must be an integer."
            )

        if position_offset < 0:
            raise ValueError(
                "position_offset must be non-negative."
            )

        if not isinstance(is_causal, bool):
            raise TypeError(
                "is_causal must be a boolean."
            )

        if x.device != self.q_proj.weight.device:
            raise ValueError(
                "Input and attention module must be on the same device."
            )

        # Autocast handles compatible mixed-precision Linear operations.
        # Outside autocast, require matching input and weight dtypes.
        if x.dtype != self.q_proj.weight.dtype:
            autocast_enabled = torch.is_autocast_enabled("cuda")

        if not autocast_enabled:
                raise ValueError(
                    f"Input dtype ({x.dtype}) and projection weight dtype "
                    f"({self.q_proj.weight.dtype}) do not match. "
                    "Use matching dtypes or CUDA autocast."
                )

        B, T, C = x.shape

        # ----------------------------------------------------
        # Q / K / V projections
        # ----------------------------------------------------

        q = self.q_proj(x)

        k = self.k_proj(x)

        v = self.v_proj(x)

        # ----------------------------------------------------
        # Reshape into attention heads
        #
        # Q: [B, n_head,    T, head_dim]
        # K: [B, n_kv_head, T, head_dim]
        # V: [B, n_kv_head, T, head_dim]
        # ----------------------------------------------------

        q = q.view(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            B, T, self.n_kv_head, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            B, T, self.n_kv_head, self.head_dim
        ).transpose(1, 2)

        # ----------------------------------------------------
        # Apply external RoPE + YaRN
        #
        # Your rope.py accepts one tensor at a time:
        #
        # rope(x, position_offset)
        #
        # Rotate Q and K independently.
        # V remains unchanged.
        # ----------------------------------------------------

        q = self.rope(q, position_offset)

        k = self.rope(k, position_offset)

        # ----------------------------------------------------
        # Grouped Query Attention + SDPA
        #
        # Query heads:  n_head
        # Key heads:    n_kv_head
        # Value heads:  n_kv_head
        #
        # enable_gqa=True allows SDPA to handle the
        # grouped-query arrangement internally.
        # ----------------------------------------------------

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=(
                self.dropout if self.training else 0.0
            ),
            is_causal=is_causal,
            enable_gqa=True,
        )

        # ----------------------------------------------------
        # Merge attention heads
        #
        # [B, n_head, T, head_dim]
        # ->
        # [B, T, n_embd]
        # ----------------------------------------------------

        y = y.transpose(1, 2).contiguous()

        y = y.view(B, T, C)

        # ----------------------------------------------------
        # Output projection
        # ----------------------------------------------------

        y = self.o_proj(y)

        # Residual dropout
        y = self.resid_dropout(y)

        return y
