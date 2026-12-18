
"""
DeepSeek-V4-Style MoE Router
============================

PURPOSE:
    Calculate routing scores and select the top-k experts for each token.

INPUT:
    x: Tensor [num_tokens, hidden_size]

INITIALIZATION VARIABLES:
    hidden_size:           Transformer embedding dimension.
    num_experts:           Total number of routed experts.
    top_k:                 Number of experts selected per token.
    scoring_func:          "sqrtsoftplus", "softmax", or "sigmoid".
    routed_scaling_factor: Multiplier applied to routing weights.
    use_expert_bias:        Enable auxiliary-loss-free correction bias.

OPERATIONS:
    1. Project tokens into expert scores.
    2. Apply the selected scoring function.
    3. Add correction bias for expert selection.
    4. Select top-k experts.
    5. Gather original scores (without correction bias).
    6. Normalize routing weights when required.
    7. Apply routed scaling.

OUTPUT:
    weights: Tensor [num_tokens, top_k]
    indices: Tensor [num_tokens, top_k]

NOTES:
    - All routing scores are calculated in FP32.
    - Correction bias does not receive gradients.
    - update_bias() can be called after a training step.
    - No Triton or custom CUDA kernels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepseekV4Router(nn.Module):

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

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k

        self.scoring_func = scoring_func.lower()
        self.route_scale = routed_scaling_factor

        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")

        if self.scoring_func not in {
            "softmax", "sigmoid", "sqrtsoftplus"
        }:
            raise ValueError(
                f"Unsupported scoring function: {scoring_func}"
            )

        # --------------------------------------------------
        # Router projection
        # --------------------------------------------------

        self.weight = nn.Parameter(
            torch.empty(num_experts, hidden_size)
        )

        nn.init.kaiming_uniform_(
            self.weight,
            a=5 ** 0.5
        )

        # --------------------------------------------------
        # Expert correction bias
        # --------------------------------------------------

        if use_expert_bias:
            self.register_buffer(
                "expert_bias",
                torch.zeros(num_experts)
            )
        else:
            self.register_buffer(
                "expert_bias",
                None
            )

    # ======================================================
    # Calculate expert scores
    # ======================================================

    def get_scores(self, x: torch.Tensor) -> torch.Tensor:

        # FP32 routing for numerical stability.
        scores = F.linear(
            x.float(),
            self.weight.float()
        )

        if self.scoring_func == "softmax":

            scores = F.softmax(scores, dim=-1)

        elif self.scoring_func == "sigmoid":

            scores = torch.sigmoid(scores)

        elif self.scoring_func == "sqrtsoftplus":

            scores = torch.sqrt(
                F.softplus(scores)
            )

        return scores

    # ======================================================
    # Forward: select experts
    # ======================================================

    def forward(self, x: torch.Tensor):

        # Original scores are used for routing weights.
        original_scores = self.get_scores(x)

        # Correction bias affects selection only.
        selection_scores = original_scores

        if self.expert_bias is not None:
            selection_scores = (
                original_scores + self.expert_bias.float()
            )

        # Select top-k experts per token.
        indices = torch.topk(
            selection_scores,
            k=self.top_k,
            dim=-1
        ).indices

        # Gather uncorrected scores.
        weights = original_scores.gather(
            dim=-1,
            index=indices
        )

        # Normalize selected weights for non-softmax scoring.
        if self.scoring_func != "softmax":

            weights = weights / (
                weights.sum(dim=-1, keepdim=True) + 1e-20
            )

        # Scale routing weights.
        weights = weights * self.route_scale

        return weights.to(x.dtype), indices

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
        Update correction bias using observed expert loads.

        INPUT:
            expert_counts: Tensor [num_experts]
                Number of tokens routed to each expert.

            update_rate: Bias adjustment magnitude.

        OPERATION:
            Underused experts receive a positive adjustment.
            Overused experts receive a negative adjustment.

        CALL:
            router.update_bias(expert_counts)
        """

        if self.expert_bias is None:
            return

        counts = expert_counts.to(
            device=self.expert_bias.device,
            dtype=torch.float32
        )

        target = counts.sum() / self.num_experts

        adjustment = torch.sign(target - counts)

        self.expert_bias.add_(
            adjustment * update_rate
        )
