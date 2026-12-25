
"""
Mixture of Experts (MoE) with Squared ReLU
===========================================

Purpose:
    Replace a standard Transformer MLP with routed Squared ReLU
    experts and an optional always-active shared expert.

Dependencies:
    squaredrelu.py:
        SquaredReLU(dim, hidden_dim, bias=False)

    router.py:
        MoERouter

Squared ReLU expert:
    FFN(x) = W_down(ReLU(W_up(x)) ** 2)

Input:
    x: Tensor [batch_size, seq_len, hidden_size]

Initialization:
    hidden_size:
        Transformer embedding dimension.

    intermediate_size:
        Internal dimension of each routed expert.

    num_experts:
        Number of routed experts.

    top_k:
        Number of routed experts selected per token.

    scoring_func:
        Router scoring function.

    routed_scaling_factor:
        Multiplier applied to routing weights.

    shared_expert:
        Enables one always-active shared expert.

    shared_intermediate_size:
        Internal dimension of the shared expert.
        Defaults to intermediate_size.

    use_expert_bias:
        Enables auxiliary-loss-free routing correction.

    bias_update_rate:
        Router correction bias adjustment magnitude.

Forward:
    1. Flatten input tokens.
    2. Calculate top-k expert assignments.
    3. Dispatch tokens to selected experts.
    4. Run the Squared ReLU expert.
    5. Weight expert outputs by routing scores.
    6. Accumulate routed outputs in FP32.
    7. Add the shared expert output.
    8. Restore original shape and dtype.

Router statistics:
    Expert assignment counts accumulate across forward calls.

    update_router_bias():
        Updates router correction bias and resets counts.

    reset_router_stats():
        Clears accumulated counts without updating bias.

Implementation:
    - Standard PyTorch operations.
    - No Triton or custom CUDA kernels.
    - Expert dispatch uses a Python loop.
    - Shared expert output is not multiplied by a routing weight.
"""

import torch
import torch.nn as nn
import torch.distributed as dist

from .squaredrelu import SquaredReLU
from .router import MoERouter


# ==========================================================
# Individual Squared ReLU Expert
# ==========================================================

class SquaredReLUExpert(nn.Module):
    """
    One independent Squared ReLU MLP expert.

    Input:
        x: [num_tokens, hidden_size]

    Output:
        [num_tokens, hidden_size]
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
    ):
        super().__init__()

        self.mlp = SquaredReLU(
            dim=hidden_size,
            hidden_dim=intermediate_size,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match the input dtype to the expert's parameters.
        x = x.to(dtype=self.mlp.up_proj.weight.dtype)

        # SquaredReLU performs:
        # up projection -> ReLU -> square -> down projection.
        return self.mlp(x)


# ==========================================================
# Complete Mixture of Experts
# ==========================================================

class MixtureOfExperts(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int = 16,
        top_k: int = 2,
        scoring_func: str = "sqrtsoftplus",
        routed_scaling_factor: float = 1.0,
        shared_expert: bool = True,
        shared_intermediate_size: int = None,
        use_expert_bias: bool = True,
        bias_update_rate: float = 0.001,
    ):
        super().__init__()

        # --------------------------------------------------
        # Validate configuration
        # --------------------------------------------------

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

        if intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive")

        if num_experts <= 0:
            raise ValueError("num_experts must be positive")

        if not 1 <= top_k <= num_experts:
            raise ValueError(
                "top_k must be between 1 and num_experts"
            )

        if shared_intermediate_size is None:
            shared_intermediate_size = intermediate_size

        if shared_intermediate_size <= 0:
            raise ValueError(
                "shared_intermediate_size must be positive"
            )

        if bias_update_rate < 0:
            raise ValueError("bias_update_rate cannot be negative")

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.bias_update_rate = bias_update_rate

        # --------------------------------------------------
        # Router
        # --------------------------------------------------

        self.router = MoERouter(
            hidden_size=hidden_size,
            num_experts=num_experts,
            top_k=top_k,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            use_expert_bias=use_expert_bias,
        )

        # --------------------------------------------------
        # Routed Squared ReLU experts
        # --------------------------------------------------

        self.experts = nn.ModuleList([
            SquaredReLUExpert(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
            )
            for _ in range(num_experts)
        ])

        # --------------------------------------------------
        # Optional always-active shared expert
        # --------------------------------------------------

        if shared_expert:
            self.shared_expert = SquaredReLUExpert(
                hidden_size=hidden_size,
                intermediate_size=shared_intermediate_size,
            )
        else:
            self.shared_expert = None

        # --------------------------------------------------
        # Accumulated expert assignment statistics
        # --------------------------------------------------

        self.register_buffer(
            "pending_expert_counts",
            torch.zeros(
                num_experts,
                dtype=torch.long,
            ),
            persistent=False,
        )

    # ======================================================
    # Router statistics
    # ======================================================

    @torch.no_grad()
    def reset_router_stats(self):
        """
        Clear accumulated expert assignment counts.
        """

        self.pending_expert_counts.zero_()

    @torch.no_grad()
    def get_router_stats(self):
        """
        Returns:
            Tensor [num_experts] containing accumulated
            assignment counts since the last reset.
        """

        return self.pending_expert_counts.clone()

    @torch.no_grad()
    def update_router_bias(self):
        """
        Update router correction bias after an optimizer step.

        Counts from multiple forward passes are accumulated
        before this method is called.

        Distributed training:
            Counts are summed across workers before updating
            the router bias.

        Returns:
            Aggregated expert assignment counts.
        """

        counts = self.pending_expert_counts.clone()

        # Combine assignment counts across distributed workers.
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(
                counts,
                op=dist.ReduceOp.SUM,
            )

        # Update the router's correction bias.
        self.router.update_bias(
            expert_counts=counts,
            update_rate=self.bias_update_rate,
        )

        # Begin a new statistics collection period.
        self.reset_router_stats()

        return counts

    # ======================================================
    # Forward
    # ======================================================

    def forward(
        self,
        x: torch.Tensor,
        track_router_stats: bool = True,
    ) -> torch.Tensor:
        """
        Input:
            x:
                [batch_size, seq_len, hidden_size]

            track_router_stats:
                Whether to accumulate expert assignment counts.

        Output:
            [batch_size, seq_len, hidden_size]
        """

        if x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected hidden dimension {self.hidden_size}, "
                f"got {x.shape[-1]}"
            )

        original_shape = x.shape
        original_dtype = x.dtype

        # --------------------------------------------------
        # Flatten batch and sequence dimensions
        # --------------------------------------------------

        x_flat = x.reshape(
            -1,
            self.hidden_size,
        )

        # --------------------------------------------------
        # Select top-k experts for every token
        # --------------------------------------------------

        weights, indices = self.router(x_flat)

        # --------------------------------------------------
        # Accumulate expert assignment statistics
        # --------------------------------------------------

        if track_router_stats:
            with torch.no_grad():
                counts = torch.bincount(
                    indices.detach().reshape(-1),
                    minlength=self.num_experts,
                )

                self.pending_expert_counts.add_(
                    counts.to(
                        device=self.pending_expert_counts.device,
                        dtype=self.pending_expert_counts.dtype,
                    )
                )

        # --------------------------------------------------
        # FP32 output accumulator
        # --------------------------------------------------

        output = torch.zeros(
            x_flat.shape,
            device=x_flat.device,
            dtype=torch.float32,
        )

        # --------------------------------------------------
        # Execute routed Squared ReLU experts
        # --------------------------------------------------

        for expert_id, expert in enumerate(self.experts):

            # Find tokens assigned to this expert.
            token_indices, topk_positions = torch.where(
                indices == expert_id
            )

            # Skip experts that received no tokens.
            if token_indices.numel() == 0:
                continue

            # Gather the expert's input tokens.
            expert_input = x_flat.index_select(
                0,
                token_indices,
            )

            # Execute Squared ReLU FFN.
            expert_output = expert(
                expert_input
            ).float()

            # Retrieve the corresponding routing weights.
            expert_weights = weights[
                token_indices,
                topk_positions,
            ].unsqueeze(-1)

            # Apply routing weights to expert outputs.
            contribution = expert_output * expert_weights

            # Add contributions to their original token positions.
            output = output.index_add(
                0,
                token_indices,
                contribution,
            )

        # --------------------------------------------------
        # Execute optional shared expert
        # --------------------------------------------------

        if self.shared_expert is not None:
            shared_output = self.shared_expert(
                x_flat
            ).float()

            # Shared expert is always active and unweighted.
            output = output + shared_output

        # --------------------------------------------------
        # Restore original shape and dtype
        # --------------------------------------------------

        return output.to(
            dtype=original_dtype
        ).reshape(original_shape)
