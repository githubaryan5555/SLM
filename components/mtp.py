
"""
Sequential Multi-Token Prediction (MTP)
========================================

Purpose:
    Implements DeepSeek-V3-style sequential Multi-Token
    Prediction as an auxiliary training module.

    MTP extends the main Transformer with configurable
    additional prediction stages.

Architecture:
    Main Transformer hidden states
          |
          v
    MTP stage 1
          |
          v
    MTP stage 2
          |
          v
         ...
          |
          v
    MTP stage N

    Every stage receives:
        1. Hidden states from the preceding stage.
        2. Embeddings of the next ground-truth token.

    The two representations are independently normalized,
    concatenated, and projected from 2D to D.

Dependencies:
    PyTorch:
        torch
        torch.nn
        torch.nn.functional

    External components supplied through block_factory:
        Transformer block containing:
            - Existing GQA + SDPA attention
            - Existing RoPE implementation
            - Existing RMSNorm implementation
            - Existing external MoE implementation

    The block factory must return a fresh, independent
    Transformer block for every MTP stage.

Shared components:
    - Main model token embedding.
    - Main model vocabulary output head.

Independent components per MTP stage:
    - Hidden RMSNorm.
    - Token embedding RMSNorm.
    - 2D -> D projection.
    - Transformer block.

Initialization variables:
    dim:
        Main Transformer embedding dimension.

    num_mtp_heads:
        Number of sequential MTP prediction stages.
        Must be >= 1 when this module is instantiated.

    block_factory:
        Callable returning a newly initialized Transformer
        block with the same Attention -> MoE structure
        as the main Transformer.

    eps:
        Epsilon used by the input normalization layers.

Forward inputs:
    tokens:
        Ground-truth token sequence [B, T].

    main_hidden:
        Main Transformer hidden states [B, T-1, D].
        These correspond to tokens[:, :-1].

    embedding:
        Shared main-model token embedding module.

    lm_head:
        Shared main-model vocabulary output head.

Forward output:
    List of MTP logits.

    Stage k predicts token position k+2,
    using zero-based indexing.

    Output shape for stage k:
        [B, T-k-2, vocab_size]

Training:
    Main next-token cross-entropy is calculated separately.

    MTP auxiliary loss:
        Average cross-entropy across all MTP stages.

    Total loss:
        main_loss + mtp_loss_weight * auxiliary_loss

Auxiliary configuration:
    num_mtp_heads:
        Controls the number of future-token prediction stages.

    mtp_loss_weight:
        Controls the contribution of auxiliary MTP loss.

Notes:
    - No standalone SwiGLU or conventional MLP.
    - No duplicate embedding or vocabulary output head.
    - No independent attention implementation.
    - No independent external MoE implementation.
    - MTP blocks have independent parameters.
    - MTP stages are sequential, not parallel.
    - MTP is intended primarily for training.
    - MTP modules can be omitted during ordinary inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rmsnorm import RMSNorm
# ============================================================
# Sequential MTP
# ============================================================

class SequentialMTP(nn.Module):

    def __init__(
        self,
        dim: int,
        num_mtp_heads: int,
        block_factory,
        eps: float = 1e-6,
    ):
        super().__init__()

        # ----------------------------------------------------
        # Configuration validation
        # ----------------------------------------------------

        if dim <= 0:
            raise ValueError("dim must be positive")

        if num_mtp_heads < 1:
            raise ValueError("num_mtp_heads must be >= 1")

        if not callable(block_factory):
            raise TypeError("block_factory must be callable")

        self.dim = dim
        self.num_mtp_heads = num_mtp_heads

        # ----------------------------------------------------
        # Independent normalization per MTP stage
        # ----------------------------------------------------

        self.hidden_norms = nn.ModuleList([
            RMSNorm(dim, eps=eps)
            for _ in range(num_mtp_heads)
        ])

        self.embed_norms = nn.ModuleList([
            RMSNorm(dim, eps=eps)
            for _ in range(num_mtp_heads)
        ])

        # ----------------------------------------------------
        # Independent concatenation projections
        #
        # Input:
        #     [B, T, 2D]
        #
        # Output:
        #     [B, T, D]
        # ----------------------------------------------------

        self.projections = nn.ModuleList([
            nn.Linear(
                dim * 2,
                dim,
                bias=False,
            )
            for _ in range(num_mtp_heads)
        ])

        # ----------------------------------------------------
        # Independent Transformer blocks
        #
        # Each block must implement:
        #     Attention -> External MoE
        #
        # block_factory must create a NEW block each time.
        # ----------------------------------------------------

        self.blocks = nn.ModuleList([
            block_factory()
            for _ in range(num_mtp_heads)
        ])

    # ========================================================
    # Forward
    # ========================================================

    def forward(
        self,
        tokens: torch.Tensor,
        main_hidden: torch.Tensor,
        embedding: nn.Module,
        lm_head: nn.Module,
    ):
        """
        Args:
            tokens:
                [B, T] ground-truth token sequence.

            main_hidden:
                [B, T-1, D] main Transformer hidden states.

            embedding:
                Shared token embedding.

            lm_head:
                Shared vocabulary output head.

        Returns:
            List of logits, one per sequential MTP stage.
        """

        # ----------------------------------------------------
        # Input validation
        # ----------------------------------------------------

        if tokens.ndim != 2:
            raise ValueError(
                "tokens must have shape [B, T]"
            )

        if main_hidden.ndim != 3:
            raise ValueError(
                "main_hidden must have shape [B, T-1, D]"
            )

        if main_hidden.shape[-1] != self.dim:
            raise ValueError(
                f"Expected hidden dimension {self.dim}, "
                f"got {main_hidden.shape[-1]}"
            )

        if tokens.shape[0] != main_hidden.shape[0]:
            raise ValueError(
                "tokens and main_hidden batch sizes differ"
            )

        if main_hidden.shape[1] != tokens.shape[1] - 1:
            raise ValueError(
                "main_hidden must correspond to tokens[:, :-1]"
            )

        if tokens.shape[1] < self.num_mtp_heads + 2:
            raise ValueError(
                "Sequence is too short for the configured MTP depth"
            )

        # ----------------------------------------------------
        # Initialize sequential hidden state
        # ----------------------------------------------------

        hidden = main_hidden

        mtp_logits = []

        # ----------------------------------------------------
        # Sequential prediction stages
        # ----------------------------------------------------

        for k in range(self.num_mtp_heads):

            # ------------------------------------------------
            # Align previous hidden state
            #
            # Stage 0:
            #     main_hidden[:, :-1]
            #
            # Stage 1:
            #     previous MTP hidden[:, :-1]
            #
            # Each stage shortens the sequence by one.
            # ------------------------------------------------

            previous_hidden = hidden[:, :-1, :]

            # ------------------------------------------------
            # Obtain the next ground-truth token embedding
            #
            # Stage 0:
            #     tokens[:, 1:-1]
            #
            # Stage 1:
            #     tokens[:, 2:-1]
            #
            # This aligns the embedding with previous_hidden.
            # ------------------------------------------------

            next_tokens = tokens[:, k + 1:-1]

            next_embedding = embedding(next_tokens)

            # ------------------------------------------------
            # Normalize both representations
            # ------------------------------------------------

            normalized_hidden = self.hidden_norms[k](
                previous_hidden
            )

            normalized_embedding = self.embed_norms[k](
                next_embedding
            )

            # ------------------------------------------------
            # Concatenate and project
            #
            # [B, T-k-2, 2D]
            #       |
            #       v
            # [B, T-k-2, D]
            # ------------------------------------------------

            combined = torch.cat(
                [
                    normalized_hidden,
                    normalized_embedding,
                ],
                dim=-1,
            )

            combined = self.projections[k](combined)

            # ------------------------------------------------
            # Existing Transformer block
            #
            # Attention -> External MoE
            #
            # The block must accept [B, T, D] and return
            # [B, T, D].
            # ------------------------------------------------

            hidden = self.blocks[k](combined)

            # ------------------------------------------------
            # Shared vocabulary output head
            # ------------------------------------------------

            logits = lm_head(hidden)

            mtp_logits.append(logits)

        return mtp_logits


# ============================================================
# MTP Auxiliary Training Loss
# ============================================================

def mtp_training_loss(
    mtp_logits,
    tokens: torch.Tensor,
    main_loss: torch.Tensor,
    mtp_loss_weight: float = 0.3,
):
    """
    Calculate the combined main and MTP training loss.

    Args:
        mtp_logits:
            List returned by SequentialMTP.

        tokens:
            Complete ground-truth sequence [B, T].

        main_loss:
            Main next-token cross-entropy loss.

        mtp_loss_weight:
            Auxiliary MTP loss multiplier.

    Returns:
        total_loss:
            Main loss + weighted MTP auxiliary loss.

        mtp_losses:
            Individual loss for every MTP stage.
    """

    if mtp_loss_weight < 0:
        raise ValueError(
            "mtp_loss_weight cannot be negative"
        )

    if len(mtp_logits) == 0:
        return main_loss, []

    if tokens.ndim != 2:
        raise ValueError("tokens must have shape [B, T]")

    mtp_losses = []

    # --------------------------------------------------------
    # Calculate individual prediction losses
    # --------------------------------------------------------

    for k, logits in enumerate(mtp_logits):

        # Stage 0 predicts token position 2.
        # Stage 1 predicts token position 3.
        # Stage k predicts token position k+2.

        targets = tokens[:, k + 2:]

        if logits.shape[:2] != targets.shape:
            raise ValueError(
                f"MTP stage {k} shape mismatch: "
                f"logits={tuple(logits.shape)}, "
                f"targets={tuple(targets.shape)}"
            )

        loss = F.cross_entropy(
            logits.reshape(
                -1,
                logits.size(-1),
            ).float(),

            targets.reshape(-1),
        )

        mtp_losses.append(loss)

    # --------------------------------------------------------
    # Average all MTP prediction losses
    # --------------------------------------------------------

    auxiliary_loss = torch.stack(
        mtp_losses
    ).mean()

    # --------------------------------------------------------
    # Combined training objective
    # --------------------------------------------------------

    total_loss = (
        main_loss
        + mtp_loss_weight * auxiliary_loss
    )

    return total_loss, mtp_losses
