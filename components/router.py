
"""
MoE Router
==========

Purpose:
    Select the top-k experts for every input token.

Input:
    x: Tensor [..., hidden_size]

Initialization variables:
    hidden_size:
        Transformer embedding dimension.

    num_experts:
        Total number of routed experts.

    top_k:
        Number of experts selected per token.

    scoring_func:
        "sqrtsoftplus", "softmax", or "sigmoid".

    routed_scaling_factor:
        Multiplier applied to the final routing weights.

    use_expert_bias:
        Enables auxiliary-loss-free expert load balancing.

Forward output:
    weights: Tensor [num_tokens, top_k], FP32.
    indices: Tensor [num_tokens, top_k], int64.

Operations:
    1. Calculate expert scores.
    2. Apply the selected scoring function.
    3. Add correction bias for expert selection.
    4. Select top-k experts.
    5. Gather original scores without correction bias.
    6. Normalize selected weights when required.
    7. Apply routing scale.

Bias update:
    update_bias(expert_counts, update_rate)

    Underused experts receive positive bias adjustments.
    Overused experts receive negative bias adjustments.

Notes:
    - Router scores and routing weights use FP32.
    - Correction bias is not gradient-trained.
    - Bias updates happen outside the optimizer.
    - No Triton or custom CUDA kernels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoERouter(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int = 2,
        scoring_func: str = "sqrtsoftplus",
        routed_scaling_factor: float = 1.0,
        use_expert_bias: bool = True,
    ):
        super().__init__()

        # --------------------------------------------------
        # Configuration
        # --------------------------------------------------

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

        if num_experts <= 0:
            raise ValueError("num_experts must be positive")

        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")

        scoring_func = scoring_func.lower()

        if scoring_func not in (
            "softmax",
            "sigmoid",
            "sqrtsoftplus",
        ):
            raise ValueError(
                f"Unsupported scoring function: {scoring_func}"
            )

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k

        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor

        # --------------------------------------------------
        # Router projection
        # --------------------------------------------------

        self.weight = nn.Parameter(
            torch.empty(num_experts, hidden_size)
        )

        nn.init.kaiming_uniform_(
            self.weight,
            a=5 ** 0.5,
        )

        # --------------------------------------------------
        # Auxiliary-loss-free correction bias
        # --------------------------------------------------

        if use_expert_bias:

            self.register_buffer(
                "expert_bias",
                torch.zeros(num_experts),
            )

        else:

            self.register_buffer(
                "expert_bias",
                None,
            )

    # ======================================================
    # Expert scoring
    # ======================================================

    def get_scores(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [num_tokens, hidden_size]

        Output:
            scores: [num_tokens, num_experts], FP32
        """

        scores = F.linear(
            x.float(),
            self.weight.float(),
        )

        if self.scoring_func == "softmax":

            scores = F.softmax(
                scores,
                dim=-1,
            )

        elif self.scoring_func == "sigmoid":

            scores = torch.sigmoid(scores)

        elif self.scoring_func == "sqrtsoftplus":

            scores = torch.sqrt(
                F.softplus(scores)
            )

        return scores

    # ======================================================
    # Forward: top-k routing
    # ======================================================

    def forward(self, x: torch.Tensor):
        """
        Input:
            x: [num_tokens, hidden_size]

        Output:
            weights: [num_tokens, top_k], FP32
            indices: [num_tokens, top_k], int64
        """

        # Original scores are used for routing weights.
        original_scores = self.get_scores(x)

        # Correction bias changes expert selection only.
        if self.expert_bias is not None:

            selection_scores = (
                original_scores
                + self.expert_bias.float()
            )

        else:

            selection_scores = original_scores

        # Select top-k experts.
        indices = torch.topk(
            selection_scores,
            k=self.top_k,
            dim=-1,
        ).indices

        # Gather original scores without correction bias.
        weights = original_scores.gather(
            dim=-1,
            index=indices,
        )

        # Normalize selected scores for sigmoid and
        # sqrtsoftplus routing.
        #
        # Softmax scores are already normalized across
        # all experts, so they are not renormalized here.
        if self.scoring_func != "softmax":

            weights = weights / (
                weights.sum(
                    dim=-1,
                    keepdim=True,
                ) + 1e-20
            )

        # Apply routed scaling factor.
        weights = weights * self.routed_scaling_factor

        return weights, indices

    # ======================================================
    # Auxiliary-loss-free bias update
    # ======================================================

    @torch.no_grad()
    def update_bias(
        self,
        expert_counts: torch.Tensor,
        update_rate: float = 0.001,
    ):
        """
        Update correction bias from observed expert loads.

        Input:
            expert_counts:
                [num_experts]
                Number of token assignments per expert.

            update_rate:
                Bias adjustment magnitude.

        Operation:
            Underused experts receive positive adjustments.
            Overused experts receive negative adjustments.

        Call:
            router.update_bias(expert_counts)
        """

        if self.expert_bias is None:
            return

        if update_rate < 0:
            raise ValueError("update_rate cannot be negative")

        counts = expert_counts.to(
            device=self.expert_bias.device,
            dtype=torch.float32,
        )

        if counts.numel() != self.num_experts:
            raise ValueError("Invalid expert_counts size")

        target_load = counts.sum() / self.num_experts

        adjustment = torch.sign(
            target_load - counts
        )

        self.expert_bias.add_(
            adjustment.to(self.expert_bias.dtype)
            * update_rate
        )
