
"""
DeepSeek-V4-Style Mixture of Experts
=====================================

PURPOSE:
    Replace a standard Transformer MLP with a routed MoE layer.

INPUT:
    x: Tensor [batch_size, seq_len, hidden_size]

INITIALIZATION VARIABLES:
    hidden_size:           Transformer embedding dimension.
    intermediate_size:     Hidden dimension inside each expert.
    num_experts:           Number of routed experts.
    top_k:                 Number of active routed experts per token.
    scoring_func:          Router scoring function.
    routed_scaling_factor: Routing weight multiplier.
    swiglu_limit:          Optional SwiGLU activation clamp.
    use_expert_bias:       Enable router correction bias.
    shared_expert:         Enable one always-active expert.

OPERATIONS:
    1. Flatten input tokens.
    2. Calculate router scores.
    3. Select top-k experts for every token.
    4. Dispatch tokens to their selected experts.
    5. Multiply expert outputs by routing weights.
    6. Accumulate routed expert outputs.
    7. Add shared expert output.
    8. Restore original input shape.

OUTPUT:
    Tensor [batch_size, seq_len, hidden_size]

EXPERT:
    Each expert is a SwiGLU MLP:

        gate = SiLU(W1(x))
        up   = W3(x)
        out  = W2(gate * up)

NOTES:
    - FP32 activation multiplication and output accumulation.
    - Expert weights follow the model's parameter dtype.
    - Shared expert processes every token.
    - Uses standard PyTorch dispatch operations.
    - Reference implementation; Python expert dispatch is
      not optimized for maximum GPU throughput.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .router import DeepseekV4Router


# ==========================================================
# Individual SwiGLU Expert
# ==========================================================

class DeepseekV4Expert(nn.Module):
    """
    One independent SwiGLU MLP expert.

    INPUT:
        x: Tensor [num_tokens, hidden_size]

    VARIABLES:
        hidden_size:      Input/output dimension.
        intermediate_size: Expert's internal dimension.
        swiglu_limit:     Optional activation clamp.

    OUTPUT:
        Tensor [num_tokens, hidden_size]
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float = 0.0,
    ):
        super().__init__()

        self.w1 = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False
        )

        self.w3 = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False
        )

        self.w2 = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=False
        )

        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # Gate and up projections.
        gate = self.w1(x).float()
        up = self.w3(x).float()

        # Optional activation clamping.
        if self.swiglu_limit > 0:

            up = up.clamp(
                -self.swiglu_limit,
                self.swiglu_limit
            )

            gate = gate.clamp(
                max=self.swiglu_limit
            )

        # SwiGLU activation in FP32.
        hidden = F.silu(gate) * up

        # Down projection using parameter dtype.
        output = self.w2(
            hidden.to(self.w2.weight.dtype)
        )

        return output


# ==========================================================
# Complete Mixture of Experts
# ==========================================================

class DeepseekV4MoE(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int = 16,
        top_k: int = 2,
        scoring_func: str = "sqrtsoftplus",
        routed_scaling_factor: float = 1.0,
        swiglu_limit: float = 0.0,
        use_expert_bias: bool = True,
        shared_expert: bool = True,
    ):
        super().__init__()

        # --------------------------------------------------
        # Configuration
        # --------------------------------------------------

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.has_shared_expert = shared_expert

        # --------------------------------------------------
        # Router
        # --------------------------------------------------

        self.router = DeepseekV4Router(
            hidden_size=hidden_size,
            num_experts=num_experts,
            top_k=top_k,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            use_expert_bias=use_expert_bias,
        )

        # --------------------------------------------------
        # Routed experts
        # --------------------------------------------------

        self.experts = nn.ModuleList([

            DeepseekV4Expert(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                swiglu_limit=swiglu_limit,
            )

            for _ in range(num_experts)
        ])

        # --------------------------------------------------
        # Always-active shared expert
        # --------------------------------------------------

        if shared_expert:

            self.shared_expert = DeepseekV4Expert(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                swiglu_limit=swiglu_limit,
            )

        else:
            self.shared_expert = None

    # ======================================================
    # Forward
    # ======================================================

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # Preserve original dimensions.
        original_shape = x.shape

        # Flatten batch and sequence dimensions.
        x_flat = x.reshape(
            -1,
            self.hidden_size
        )

        # --------------------------------------------------
        # Router selection
        # --------------------------------------------------

        weights, indices = self.router(x_flat)

        # FP32 output accumulator.
        output = torch.zeros(
            x_flat.shape,
            device=x.device,
            dtype=torch.float32
        )

        # --------------------------------------------------
        # Token dispatch and expert computation
        # --------------------------------------------------

        for expert_id, expert in enumerate(self.experts):

            # Find tokens assigned to this expert.
            token_idx, topk_idx = torch.where(
                indices == expert_id
            )

            # Skip unused experts.
            if token_idx.numel() == 0:
                continue

            # Gather selected tokens.
            expert_input = x_flat.index_select(
                0,
                token_idx
            )

            # Run expert MLP.
            expert_output = expert(
                expert_input
            ).float()

            # Retrieve corresponding routing weights.
            expert_weights = weights[
                token_idx,
                topk_idx
            ].float().unsqueeze(-1)

            # Weighted expert contribution.
            contribution = expert_output * expert_weights

            # Accumulate contributions.
            output = output.index_add(
                0,
                token_idx,
                contribution
            )

        # --------------------------------------------------
        # Shared expert
        # --------------------------------------------------

        if self.shared_expert is not None:

            shared_output = self.shared_expert(
                x_flat
            ).float()

            output = output + shared_output

        # --------------------------------------------------
        # Restore dimensions and dtype
        # --------------------------------------------------

        return output.to(x.dtype).reshape(
            original_shape
        )
