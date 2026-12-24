
"""
Grouped Query Attention (GQA) + PyTorch Scaled Dot Product Attention
+ Sparse Value Residual Learning (ResFormer).

Components:
    - Q/K/V linear projections
    - External RoPE
    - Grouped Query Attention
    - Native PyTorch SDPA
    - Sparse ResFormer value residual
    - Output projection
    - Residual dropout

Input:
    x: [batch, sequence_length, n_embd]

Optional:
    value_residual:
        First-layer V tensor [B, n_kv_head, T, head_dim].

    return_value:
        If True, return (attention_output, current_V).

Notes:
    - RoPE is applied to Q and K only.
    - GQA is handled by SDPA with enable_gqa=True.
    - No manual K/V repetition.
    - No custom CUDA or Triton kernels.
    - Full-sequence attention only; no KV cache.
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
        resformer_value_weight: float = 0.5,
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
            raise ValueError("n_embd must be divisible by n_head.")

        if n_head % n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head.")

        if not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be numeric.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        if not isinstance(rope, nn.Module):
            raise TypeError("rope must be a PyTorch nn.Module.")

        if not hasattr(rope, "inv_freq"):
            raise ValueError("RoPE must expose an inv_freq buffer.")

        if not isinstance(resformer_value_weight, (int, float)):
            raise TypeError(
                "resformer_value_weight must be numeric."
            )

        if not 0.0 <= resformer_value_weight <= 1.0:
            raise ValueError(
                "resformer_value_weight must be between 0 and 1."
            )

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

        self.resformer_value_weight = float(
            resformer_value_weight
        )

        # ----------------------------------------------------
        # Validate RoPE dimension
        # ----------------------------------------------------

        rope_dim = rope.inv_freq.numel() * 2

        if rope_dim != self.head_dim:
            raise ValueError(
                f"RoPE dimension must equal head_dim "
                f"({self.head_dim}), but got {rope_dim}."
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
        # Output projection
        # ----------------------------------------------------

        self.o_proj = nn.Linear(
            n_embd,
            n_embd,
            bias=bias,
        )

        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0,
        is_causal: bool = True,
        value_residual: torch.Tensor = None,
        return_value: bool = False,
    ):

        # ----------------------------------------------------
        # Input validation
        # ----------------------------------------------------

        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                f"Expected x with shape [B, T, C], got {x.ndim} dimensions."
            )

        if not x.is_floating_point():
            raise TypeError("Input x must have a floating-point dtype.")

        B, T, C = x.shape

        if C != self.n_embd:
            raise ValueError(
                f"Expected embedding dimension {self.n_embd}, got {C}."
            )

        if B <= 0 or T <= 0:
            raise ValueError(
                "Batch size and sequence length must be positive."
            )

        if not isinstance(position_offset, int) or isinstance(
            position_offset, bool
        ):
            raise TypeError("position_offset must be an integer.")

        if position_offset < 0:
            raise ValueError("position_offset must be non-negative.")

        if not isinstance(is_causal, bool):
            raise TypeError("is_causal must be a boolean.")

        if not isinstance(return_value, bool):
            raise TypeError("return_value must be a boolean.")

        if value_residual is not None:
            if not isinstance(value_residual, torch.Tensor):
                raise TypeError(
                    "value_residual must be a torch.Tensor."
                )

        # ----------------------------------------------------
        # Device validation
        # ----------------------------------------------------

        expected_device = self.q_proj.weight.device

        if x.device != expected_device:
            raise ValueError(
                f"Input is on {x.device}, but attention is on "
                f"{expected_device}."
            )

        if self.rope.inv_freq.device != x.device:
            raise ValueError(
                "RoPE and attention input must be on the same device."
            )

        # ----------------------------------------------------
        # Dtype validation
        # ----------------------------------------------------

        if x.dtype != self.q_proj.weight.dtype:

            autocast_enabled = torch.is_autocast_enabled(
                x.device.type
            )

            if not autocast_enabled:
                raise ValueError(
                    f"Input dtype ({x.dtype}) and projection weight "
                    f"dtype ({self.q_proj.weight.dtype}) do not match. "
                    f"Use matching dtypes or enable autocast for "
                    f"{x.device.type}."
                )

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
        # Sparse ResFormer value residual
        #
        # V' = alpha * V1 + (1 - alpha) * V_current
        #
        # The first layer returns its original V.
        # Selected deeper layers receive that V as input.
        # ----------------------------------------------------

        if value_residual is not None:

            if value_residual.shape != v.shape:
                raise ValueError(
                    f"Value residual shape mismatch: "
                    f"expected {tuple(v.shape)}, "
                    f"got {tuple(value_residual.shape)}."
                )

            if value_residual.device != v.device:
                raise ValueError(
                    "Value residual and current V must be "
                    "on the same device."
                )

            if value_residual.dtype != v.dtype:
                raise ValueError(
                    "Value residual and current V must "
                    "have the same dtype."
                )

            alpha = self.resformer_value_weight

            v = (
                alpha * value_residual
                + (1.0 - alpha) * v
            )

        # ----------------------------------------------------
        # Apply external RoPE
        # ----------------------------------------------------

        q = self.rope(q, position_offset)
        k = self.rope(k, position_offset)

        # ----------------------------------------------------
        # Grouped Query Attention + SDPA
        # ----------------------------------------------------

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
            enable_gqa=True,
        )

        # ----------------------------------------------------
        # Merge attention heads
        # ----------------------------------------------------

        y = y.transpose(1, 2).contiguous()
        y = y.view(B, T, C)

        # ----------------------------------------------------
        # Output projection
        # ----------------------------------------------------

        y = self.o_proj(y)

        # Residual dropout
        y = self.resid_dropout(y)

        # ----------------------------------------------------
        # Optional return of current V
        # ----------------------------------------------------

        if return_value:
            return y, v

        return y
