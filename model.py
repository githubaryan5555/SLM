import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import ModelConfig
    from .components.attention import CausalSelfAttention
    from .components.moe import MixtureOfExperts
    from .components.mtp import SequentialMTP, mtp_training_loss
    from .components.rmsnorm import RMSNorm
    from .components.rope import RoPE
except ImportError:
    from config import ModelConfig
    from components.attention import CausalSelfAttention
    from components.moe import MixtureOfExperts
    from components.mtp import SequentialMTP, mtp_training_loss
    from components.rmsnorm import RMSNorm
    from components.rope import RoPE


class TransformerBlock(nn.Module):
    """
    One Transformer block.

    Architecture:
        Input
          |
        Causal GQA + SDPA Attention
          |
        Residual + RMSNorm
          |
        Routed SwiGLU MoE
          |
        Residual + RMSNorm
          |
        Output

    Attention, RoPE, MoE, routing and SwiGLU are
    imported from the existing components directory.
    """

    def __init__(self, config):
        super().__init__()

        head_dim = config.n_embd // config.n_head

        # Each block has its own RoPE instance.
        rope = RoPE(
            dim=head_dim,
            original_max_seq_len=config.rope_original_max_seq_len,
            scaling_factor=config.rope_scaling_factor,
            base=config.rope_base,
            beta_fast=config.rope_beta_fast,
            beta_slow=config.rope_beta_slow,
        )

        self.attn = CausalSelfAttention(
            n_embd=config.n_embd,
            n_head=config.n_head,
            n_kv_head=config.n_kv_head,
            rope=rope,
            dropout=config.dropout,
            bias=config.bias,
        )

        self.moe = MixtureOfExperts(
            hidden_size=config.n_embd,
            intermediate_size=config.expert_intermediate_size,
            num_experts=config.num_experts,
            top_k=config.top_k,
            scoring_func=config.router_scoring_func,
            routed_scaling_factor=config.routed_scaling_factor,
            shared_expert=config.use_shared_expert,
            shared_intermediate_size=config.shared_expert_intermediate_size,
            use_expert_bias=config.use_expert_bias,
            bias_update_rate=config.router_bias_update_rate,
        )

        # Post-residual normalization.
        self.attn_norm = RMSNorm(config.n_embd, config.rmsnorm_eps)
        self.moe_norm = RMSNorm(config.n_embd, config.rmsnorm_eps)

    def forward(self, x):
        x = self.attn_norm(x + self.attn(x))

        x = self.moe_norm(
            x + self.moe(
                x,
                track_router_stats=self.training,
            )
        )
    
        return x


class SLM(nn.Module):
    """
    Complete language model.

    Main architecture:
        Token IDs
           |
        Token Embedding
           |
        Transformer Blocks
           |
        Final RMSNorm
           |
        Vocabulary Head
           |
        Next-token Logits

    Optional:
        Sequential MTP auxiliary prediction heads.

    The embedding and vocabulary head can share weights.
    """

    def __init__(self, config=None):
        super().__init__()

        config = config or ModelConfig()
        self.config = config

        # Validate dimensions required by attention and RoPE.
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        if config.n_head % config.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")

        if (config.n_embd // config.n_head) % 2:
            raise ValueError("Attention head dimension must be even")

        if config.mtp_num_heads < 0:
            raise ValueError("mtp_num_heads cannot be negative")

        # Convert token IDs into hidden representations.
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.n_embd,
        )

        nn.init.normal_(
            self.token_embedding.weight,
            mean=0.0,
            std=0.02,
        )
   
        # Main Transformer.
        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.n_layer)
        ])

        self.final_norm = RMSNorm(
            config.n_embd,
            config.rmsnorm_eps,
        )

        # Convert hidden representations into vocabulary logits.
        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False,
        )

        # Optional weight tying saves vocabulary-head parameters.
        if config.weight_tying:
            self.lm_head.weight = self.token_embedding.weight

        # MTP is completely disabled when mtp_num_heads == 0.
        self.mtp = None

        if config.mtp_num_heads > 0:
            self.mtp = SequentialMTP(
                dim=config.n_embd,
                num_mtp_heads=config.mtp_num_heads,
                block_factory=lambda: TransformerBlock(config),
                eps=config.rmsnorm_eps,
            )

    def forward(self, idx, targets=None, return_loss_components=False,):
        """
        Args:
            idx:
                Input token IDs [B, T].

            targets:
                Shifted next-token targets [B, T].
                Required for training loss.

        Returns:
            logits: [B, T, vocab_size]
            loss: scalar or None

        MTP training expects targets to be the next-token
        sequence corresponding to idx.
        """

        if idx.ndim != 2:
            raise ValueError("idx must have shape [B, T]")

        if idx.size(1) == 0 or idx.size(1) > self.config.block_size:
            raise ValueError("Invalid input sequence length")

        if targets is not None and targets.shape != idx.shape:
            raise ValueError("targets must have the same shape as idx")

        # Token embeddings.
        x = self.token_embedding(idx)

        # Main Transformer.
        for block in self.blocks:
            x = block(x)

        # Final hidden representations.
        x = self.final_norm(x)

        # Next-token vocabulary predictions.
        logits = self.lm_head(x)

        loss = None
        main_loss = None
        mtp_losses = []
       
        if targets is not None:

            # Main next-token prediction loss.
            main_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
            )

            loss = main_loss

            if self.mtp is not None:

                # Reconstruct the original sequence:
                # idx       = [t0, t1, ..., t(T-1)]
                # targets   = [t1, t2, ..., tT]
                # mtp_tokens= [t0, t1, ..., tT]
                mtp_tokens = torch.cat(
                    (idx, targets[:, -1:]),
                    dim=1,
                )

                # Sequential future-token predictions.
                mtp_logits = self.mtp(
                    tokens=mtp_tokens,
                    main_hidden=x,
                    embedding=self.token_embedding,
                    lm_head=self.lm_head,
                )

                # Main loss + weighted average MTP loss.
                loss, mtp_losses = mtp_training_loss(
                    mtp_logits=mtp_logits,
                    tokens=mtp_tokens,
                    main_loss=main_loss,
                    mtp_loss_weight=self.config.mtp_loss_weight,
                )

        
        
        if return_loss_components:
            if targets is None:
                raise ValueError(
                    "targets are required when "
                    "return_loss_components=True"
                )

            return logits, loss, {
                "main": main_loss,
                "mtp": mtp_losses,
            }

        return logits, loss

    
    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
    ):
        """
        Autoregressive generation.

        Uses full-context attention recomputation.
        KV-cache decoding is not implemented in the
        existing attention component.
        """

        if temperature <= 0:
            raise ValueError("temperature must be positive")

        was_training = self.training
        self.eval()

        try:
            for _ in range(max_new_tokens):

                # Keep the context within block_size.
                idx_cond = idx[:, -self.config.block_size:]

                logits, _ = self(idx_cond)
                logits = logits[:, -1, :] / temperature

                # Optional top-k sampling.
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    threshold = torch.topk(logits, k).values[:, -1:]
                    logits = logits.masked_fill(
                        logits < threshold,
                        float("-inf"),
                    )

                probabilities = F.softmax(logits, dim=-1)

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1,
                )

                idx = torch.cat((idx, next_token), dim=1)

        finally:
            self.train(was_training)

        return idx

    @torch.no_grad()
    def update_router_bias(self):
        """
        Update auxiliary expert-balancing biases.

        Call once after an optimizer step, after all
        gradient-accumulation microbatches have run.
        """

        counts = []

        for block in self.blocks:
            counts.append(block.moe.update_router_bias())

        if self.mtp is not None:
            for block in self.mtp.blocks:
                counts.append(block.moe.update_router_bias())

        return counts

    @torch.no_grad()
    def reset_router_stats(self):
        """Clear accumulated expert assignment statistics."""

        for block in self.blocks:
            block.moe.reset_router_stats()

        if self.mtp is not None:
            for block in self.mtp.blocks:
                block.moe.reset_router_stats()

    @torch.no_grad()
    def get_router_stats(self):
        """Return expert assignment counts for every MoE layer."""

        stats = {
            f"layer_{i}": block.moe.get_router_stats()
            for i, block in enumerate(self.blocks)
        }

        if self.mtp is not None:
            stats.update({
                f"mtp_{i}": block.moe.get_router_stats()
                for i, block in enumerate(self.mtp.blocks)
            })

        return stats

    def parameter_count(self, trainable_only=False):
        """Count model parameters."""

        return sum(
            p.numel()
            for p in self.parameters()
            if not trainable_only or p.requires_grad
        )


def build_model(config=None):
    """Construct the model using the supplied ModelConfig."""

    return SLM(config or ModelConfig())
