
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rmsnorm import RMSNorm


class SequentialMTP(nn.Module):
    """
    DeepSeek-style Multi-Token Prediction.

    Exactly one MTP head.

    Input:
        tokens:     [B, T]
        main_hidden:[B, T-1, D]

    Output:
        mtp_logits: [B, T-2, vocab_size]

    The MTP head predicts the token after the main
    next-token prediction.
    """

    def __init__(
        self,
        dim: int,
        block_factory,
        eps: float = 1e-6,
    ):
        super().__init__()

        self.dim = dim

        # Normalize the main model hidden representation.
        self.hidden_norm = RMSNorm(dim, eps=eps)

        # Normalize the embedding of the next ground-truth token.
        self.embed_norm = RMSNorm(dim, eps=eps)

        # Combine both representations: 2D -> D.
        self.projection = nn.Linear(
            2 * dim,
            dim,
            bias=False,
        )

        # Independent Transformer block with attention + MoE.
        self.block = block_factory()

    def forward(
        self,
        tokens: torch.Tensor,
        main_hidden: torch.Tensor,
        embedding: nn.Module,
        lm_head: nn.Module,
    ) -> torch.Tensor:

        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [B, T]")

        if main_hidden.ndim != 3:
            raise ValueError("main_hidden must have shape [B, T-1, D]")

        if main_hidden.shape[0] != tokens.shape[0]:
            raise ValueError("Batch dimensions do not match")

        if main_hidden.shape[1] != tokens.shape[1] - 1:
            raise ValueError("main_hidden must correspond to tokens[:, :-1]")

        if main_hidden.shape[-1] != self.dim:
            raise ValueError("Incorrect hidden dimension")

        if tokens.shape[1] < 3:
            raise ValueError("Sequence must contain at least 3 tokens")

        # Main hidden states for positions 0 ... T-2.
        hidden = main_hidden[:, :-1, :]

        # Embeddings for positions 1 ... T-1.
        next_tokens = tokens[:, 1:-1]
        next_embedding = embedding(next_tokens)

        # DeepSeek-style dual-representation fusion.
        hidden = self.hidden_norm(hidden)
        next_embedding = self.embed_norm(next_embedding)

        hidden = torch.cat(
            (hidden, next_embedding),
            dim=-1,
        )

        hidden = self.projection(hidden)

        # Independent Transformer block.
        hidden = self.block(hidden)

        # Shared vocabulary prediction head.
        return lm_head(hidden)


def mtp_training_loss(
    mtp_logits: torch.Tensor,
    tokens: torch.Tensor,
    main_loss: torch.Tensor,
    mtp_loss_weight: float = 0.3,
):
    """
    One-head DeepSeek-style MTP objective.

    Returns:
        total_loss: main_loss + weight * mtp1_loss
        mtp1_loss:  individual MTP auxiliary loss
    """

    if mtp_loss_weight < 0:
        raise ValueError("mtp_loss_weight cannot be negative")

    # MTP head predicts tokens[:, 2:].
    targets = tokens[:, 2:]

    if mtp_logits.shape[:2] != targets.shape:
        raise ValueError(
            f"MTP shape mismatch: "
            f"logits={tuple(mtp_logits.shape)}, "
            f"targets={tuple(targets.shape)}"
        )

    # FP32 cross-entropy for numerical stability.
    mtp1_loss = F.cross_entropy(
        mtp_logits.reshape(-1, mtp_logits.size(-1)).float(),
        targets.reshape(-1),
    )

    # Weighted auxiliary objective.
    total_loss = (
        main_loss
        + mtp_loss_weight * mtp1_loss
    )

    return total_loss, mtp1_loss
