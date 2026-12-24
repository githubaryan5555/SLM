
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """
    GQA attention with two modes:

    Standard:
        Q/K/V projections -> RoPE -> GQA SDPA -> output projection.

    SAS:
        Q/K projections -> RoPE -> GQA SDPA
        V is identity except optionally in the first layer.
        No output projection.
        Optional shaped attention:
            alpha * V + beta * Attention(Q, K, V) - gamma * Center(V)

    Input:
        x: [B, T, C]

    Output:
        [B, T, C]
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        n_kv_head: int,
        rope: nn.Module,
        dropout: float = 0.0,
        bias: bool = False,
        sas_enabled: bool = False,
        sas_first_layer_trainable_v: bool = False,
        sas_shaped_attention: bool = True,
    ):
        super().__init__()

        if not isinstance(n_embd, int) or isinstance(n_embd, bool):
            raise TypeError("n_embd must be an integer.")
        if not isinstance(n_head, int) or isinstance(n_head, bool):
            raise TypeError("n_head must be an integer.")
        if not isinstance(n_kv_head, int) or isinstance(n_kv_head, bool):
            raise TypeError("n_kv_head must be an integer.")

        if n_embd <= 0 or n_head <= 0 or n_kv_head <= 0:
            raise ValueError("Attention dimensions must be positive.")
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head.")
        if n_head % n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head.")

        if not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be numeric.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")
        if not isinstance(rope, nn.Module):
            raise TypeError("rope must be a PyTorch nn.Module.")
        if not hasattr(rope, "inv_freq"):
            raise ValueError("RoPE must expose an inv_freq buffer.")

        if not isinstance(sas_enabled, bool):
            raise TypeError("sas_enabled must be a boolean.")
        if not isinstance(sas_first_layer_trainable_v, bool):
            raise TypeError("sas_first_layer_trainable_v must be a boolean.")
        if not isinstance(sas_shaped_attention, bool):
            raise TypeError("sas_shaped_attention must be a boolean.")

        self.n_embd = n_embd
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = n_embd // n_head
        self.groups = n_head // n_kv_head

        self.dropout = float(dropout)
        self.rope = rope

        self.sas_enabled = sas_enabled
        self.sas_shaped_attention = sas_shaped_attention

        rope_dim = rope.inv_freq.numel() * 2
        if rope_dim != self.head_dim:
            raise ValueError(
                f"RoPE dimension must equal head_dim ({self.head_dim}), "
                f"but got {rope_dim}."
            )

        # ----------------------------------------------------
        # Standard attention
        # ----------------------------------------------------

        if not self.sas_enabled:
            self.q_proj = nn.Linear(
                n_embd, n_head * self.head_dim, bias=bias
            )
            self.k_proj = nn.Linear(
                n_embd, n_kv_head * self.head_dim, bias=bias
            )
            self.v_proj = nn.Linear(
                n_embd, n_kv_head * self.head_dim, bias=bias
            )
            self.o_proj = nn.Linear(n_embd, n_embd, bias=bias)

            self.resid_dropout = nn.Dropout(dropout)

            # SAS-only parameters do not exist in standard mode.
            self.register_parameter("sas_alpha", None)
            self.register_parameter("sas_beta", None)
            self.register_parameter("sas_gamma", None)

        # ----------------------------------------------------
        # Simplified Attention (SAS)
        # ----------------------------------------------------

        else:
            self.q_proj = nn.Linear(
                n_embd, n_head * self.head_dim, bias=bias
            )
            self.k_proj = nn.Linear(
                n_embd, n_kv_head * self.head_dim, bias=bias
            )

            # The first layer may retain a trainable V projection.
            # All later layers use the input itself as V.
            if sas_first_layer_trainable_v:
                self.v_proj = nn.Linear(
                    n_embd, n_embd, bias=bias
                )

                # Initialize V as identity, not a random projection.
                nn.init.eye_(self.v_proj.weight)
                if self.v_proj.bias is not None:
                    nn.init.zeros_(self.v_proj.bias)
            else:
                self.v_proj = None

            # The paper initializes Q to zero.
            nn.init.zeros_(self.q_proj.weight)
            if self.q_proj.bias is not None:
                nn.init.zeros_(self.q_proj.bias)

            # Per-query-head shaped-attention coefficients.
            # Shape broadcasts over batch, sequence, and head dimension.
            self.sas_alpha = nn.Parameter(
                torch.ones(1, n_head, 1, 1)
            )
            self.sas_beta = nn.Parameter(
                torch.ones(1, n_head, 1, 1)
            )
            self.sas_gamma = nn.Parameter(
                torch.ones(1, n_head, 1, 1)
            )

            self.resid_dropout = nn.Dropout(dropout)

            # No output projection in SAS.
            self.o_proj = None

    def _validate_input(
        self,
        x: torch.Tensor,
        position_offset: int,
        is_causal: bool,
    ):
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor.")
        if x.ndim != 3:
            raise ValueError(
                f"Expected x with shape [B, T, C], got {x.ndim} dimensions."
            )
        if not x.is_floating_point():
            raise TypeError("Input x must have a floating-point dtype.")

        B, T, C = x.shape

        if B <= 0 or T <= 0:
            raise ValueError("Batch size and sequence length must be positive.")
        if C != self.n_embd:
            raise ValueError(
                f"Expected embedding dimension {self.n_embd}, got {C}."
            )
        if not isinstance(position_offset, int) or isinstance(
            position_offset, bool
        ):
            raise TypeError("position_offset must be an integer.")
        if position_offset < 0:
            raise ValueError("position_offset must be non-negative.")
        if not isinstance(is_causal, bool):
            raise TypeError("is_causal must be a boolean.")

        expected_device = self.q_proj.weight.device
        if x.device != expected_device:
            raise ValueError(
                f"Input is on {x.device}, but attention is on {expected_device}."
            )
        if self.rope.inv_freq.device != x.device:
            raise ValueError("RoPE and attention must be on the same device.")

        if x.dtype != self.q_proj.weight.dtype:
            autocast_enabled = torch.is_autocast_enabled(x.device.type)
            if not autocast_enabled:
                raise ValueError(
                    f"Input dtype ({x.dtype}) and projection weight dtype "
                    f"({self.q_proj.weight.dtype}) do not match. "
                    "Use matching dtypes or enable autocast."
                )

        return B, T, C

    def _center_values(
        self,
        v: torch.Tensor,
        is_causal: bool,
    ) -> torch.Tensor:
        """
        Compute C @ V without constructing C.

        v: [B, H, T, D]

        Causal:
            Each position receives the mean of values up to that position.

        Non-causal:
            Every position receives the mean over the complete sequence.
        """

        if is_causal:
            cumulative_sum = torch.cumsum(v, dim=2)

            lengths = torch.arange(
                1,
                v.size(2) + 1,
                device=v.device,
                dtype=v.dtype,
            ).view(1, 1, -1, 1)

            return cumulative_sum / lengths

        return v.mean(dim=2, keepdim=True).expand_as(v)

    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0,
        is_causal: bool = True,
    ) -> torch.Tensor:

        B, T, C = self._validate_input(
            x,
            position_offset,
            is_causal,
        )

        # ----------------------------------------------------
        # Standard attention path
        # ----------------------------------------------------

        if not self.sas_enabled:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)

            q = q.view(
                B, T, self.n_head, self.head_dim
            ).transpose(1, 2)

            k = k.view(
                B, T, self.n_kv_head, self.head_dim
            ).transpose(1, 2)

            v = v.view(
                B, T, self.n_kv_head, self.head_dim
            ).transpose(1, 2)

            q = self.rope(q, position_offset)
            k = self.rope(k, position_offset)

            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=is_causal,
                enable_gqa=True,
            )

            y = y.transpose(1, 2).contiguous().view(B, T, C)
            y = self.o_proj(y)
            return self.resid_dropout(y)

        # ----------------------------------------------------
        # SAS path
        # ----------------------------------------------------

        q = self.q_proj(x)
        k = self.k_proj(x)

        q = q.view(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            B, T, self.n_kv_head, self.head_dim
        ).transpose(1, 2)

        # Identity V uses all query heads, not the smaller
        # number of GQA key/value heads.
        if self.v_proj is None:
            v = x.view(
                B, T, self.n_head, self.head_dim
            ).transpose(1, 2)
        else:
            v = self.v_proj(x).view(
                B, T, self.n_head, self.head_dim
            ).transpose(1, 2)

        q = self.rope(q, position_offset)
        k = self.rope(k, position_offset)

        # GQA: repeat K heads to match the query-head count.
        # V already has n_head heads because SAS uses identity V.
        k = k.repeat_interleave(self.groups, dim=1)

        # Standard attention component: A @ V.
        attention_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
            enable_gqa=False,
        )

        if self.sas_shaped_attention:
            # C @ V, calculated without creating the matrix C.
            centered_values = self._center_values(v, is_causal)

            y = (
                self.sas_alpha * v
                + self.sas_beta * attention_output
                - self.sas_gamma * centered_values
            )
        else:
            y = attention_output

        y = y.transpose(1, 2).contiguous().view(B, T, C)

        return self.resid_dropout(y)
