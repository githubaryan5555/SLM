"""
Grouped Query Attention (GQA) + PyTorch Scaled Dot Product Attention.
Optimized for Memory-Bound architectures (e.g., Tesla T4).

Components:
    - Q/K/V linear projections
    - External RoPE
    - Manual Grouped Query Attention expansion (T4 optimized)
    - Native PyTorch SDPA
    - Output projection
    - Residual dropout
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
        if n_embd <= 0 or n_head <= 0 or n_kv_head <= 0:
            raise ValueError("Dimensions must be positive.")
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head.")
        if n_head % n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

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

        if rope.inv_freq.numel() * 2 != self.head_dim:
            raise ValueError(f"RoPE dimension must equal head_dim ({self.head_dim}).")

        # ----------------------------------------------------
        # Q / K / V projections (bias=False for memory savings)
        # ----------------------------------------------------
        self.q_proj = nn.Linear(n_embd, n_head * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=bias)

        # ----------------------------------------------------
        # Output projection
        # ----------------------------------------------------
        self.o_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0,
        is_causal: bool = True,
    ) -> torch.Tensor:

        B, T, C = x.shape

        # ----------------------------------------------------
        # Q / K / V projections
        # ----------------------------------------------------
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # ----------------------------------------------------
        # Reshape into attention heads + CONTIGUOUS
        # Transpose changes the view, contiguous forces a clean 
        # memory layout for the GPU to read sequentially.
        # ----------------------------------------------------
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2).contiguous()
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2).contiguous()
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2).contiguous()

        # ----------------------------------------------------
        # Apply external RoPE + CONTIGUOUS
        # Ensures the rotated tensor is perfectly packed before SDPA.
        # ----------------------------------------------------
        q = self.rope(q, position_offset).contiguous()
        k = self.rope(k, position_offset).contiguous()

        # ----------------------------------------------------
        # T4 OPTIMIZATION: Manual GQA Expansion
        # On T4, enable_gqa=True can trigger slower fallback kernels.
        # Manually repeating K/V heads guarantees the use of the 
        # fastest, most mature standard MHA cuBLAS kernels.
        # ----------------------------------------------------
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        # ----------------------------------------------------
        # Scaled Dot Product Attention
        # ----------------------------------------------------
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
            # enable_gqa is now False because we manually expanded
        )

        # ----------------------------------------------------
        # Merge attention heads + CONTIGUOUS
        # ----------------------------------------------------
        y = y.transpose(1, 2).contiguous()
        y = y.view(B, T, C)

        # ----------------------------------------------------
        # Output projection & Dropout
        # ----------------------------------------------------
        y = self.o_proj(y)
        y = self.resid_dropout(y)

        return y
