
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
    from .components.squaredrelu import SquaredReLU

except ImportError:
    from config import ModelConfig
    from components.attention import CausalSelfAttention
    from components.moe import MixtureOfExperts
    from components.mtp import SequentialMTP, mtp_training_loss
    from components.rmsnorm import RMSNorm
    from components.rope import RoPE
    from components.squaredrelu import SquaredReLU


class TransformerBlock(nn.Module):
    """
    Transformer block with standard attention or SAS.

    Main model:
        MoE FFN

    MTP block:
        Dense SquaredReLU FFN

    Standard mode:
        Original attention residual and FFN residual.

    SAS mode:
        No attention residual.
        Scaled FFN residual.
    """

    def __init__(
        self,
        config,
        use_moe=True,
        layer_idx=0,
        use_sas=None,
    ):
        super().__init__()

        head_dim = config.n_embd // config.n_head

        rope = RoPE(
            dim=head_dim,
            original_max_seq_len=config.rope_original_max_seq_len,
            scaling_factor=config.rope_scaling_factor,
            base=config.rope_base,
            beta_fast=config.rope_beta_fast,
            beta_slow=config.rope_beta_slow,
        )

        self.sas_enabled = (
            config.sas_enabled if use_sas is None else use_sas
        )

        self.attn = CausalSelfAttention(
            n_embd=config.n_embd,
            n_head=config.n_head,
            n_kv_head=config.n_kv_head,
            rope=rope,
            dropout=config.dropout,
            bias=config.bias,
            sas_enabled=self.sas_enabled,
            sas_first_layer_trainable_v=(
                config.sas_first_layer_trainable_v and layer_idx == 0
            ),
            sas_shaped_attention=config.sas_shaped_attention,
        )

        self.use_moe = use_moe

        if self.use_moe:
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
        else:
            self.dense_mlp = SquaredReLU(
                dim=config.n_embd,
                hidden_dim=config.mtp_intermediate_size,
                bias=config.bias,
            )

        self.attn_norm = RMSNorm(
            config.n_embd,
            config.rmsnorm_eps,
        )
        self.moe_norm = RMSNorm(
            config.n_embd,
            config.rmsnorm_eps,
        )

        if self.sas_enabled:
            # Paper-style downscaled FFN residual.
            self.beta_ff = nn.Parameter(
                torch.tensor(
                    0.4 * (config.n_layer ** -0.5),
                    dtype=torch.float32,
                )
            )
        else:
            self.register_parameter("beta_ff", None)

    def forward(self, x):

        # ----------------------------------------------------
        # Simplified Attention block
        # ----------------------------------------------------

        if self.sas_enabled:
            # No attention residual:
            # h = SAS(Norm(x))
            h = self.attn(self.attn_norm(x))

            # FFN/MoE branch.
            normalized_h = self.moe_norm(h)

            if self.use_moe:
                ffn_output = self.moe(
                    normalized_h,
                    track_router_stats=self.training,
                )
            else:
                ffn_output = self.dense_mlp(normalized_h)

            # Keep only the scaled FFN residual.
            x = h + self.beta_ff.to(dtype=h.dtype) * ffn_output

            return x

        # ----------------------------------------------------
        # Original Transformer block
        # ----------------------------------------------------

        x = self.attn_norm(x + self.attn(x))

        if self.use_moe:
            ffn_output = self.moe(
                x,
                track_router_stats=self.training,
            )
        else:
            ffn_output = self.dense_mlp(x)

        x = self.moe_norm(x + ffn_output)

        return x


class SLM(nn.Module):
    """
    Complete language model.

    Main model:
        Token Embedding
        -> Transformer Blocks
        -> Final RMSNorm
        -> Shared LM Head

    Optional MTP:
        Main hidden + next-token embedding
        -> Projection
        -> Independent Transformer Block
        -> Shared LM Head

    Exactly one MTP head is supported.
    """

    def __init__(self, config=None):
        super().__init__()

        config = config or ModelConfig()
        self.config = config

        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        if config.n_head % config.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")

        if (config.n_embd // config.n_head) % 2:
            raise ValueError("Attention head dimension must be even")

        if config.mtp_num_heads not in (0, 1):
            raise ValueError("mtp_num_heads must be 0 or 1")

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.n_embd,
        )

        nn.init.normal_(
            self.token_embedding.weight,
            mean=0.0,
            std=0.02,
        )

        # Pass the layer index so only layer 0 can have
        # the optional trainable SAS V projection.
        self.blocks = nn.ModuleList([
            TransformerBlock(
                config,
                layer_idx=i,
            )
            for i in range(config.n_layer)
        ])

        self.final_norm = RMSNorm(
            config.n_embd,
            config.rmsnorm_eps,
        )

        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False,
        )

        if config.weight_tying:
            self.lm_head.weight = self.token_embedding.weight

        self.mtp = None

        if config.mtp_num_heads == 1:
            self.mtp = SequentialMTP(
                dim=config.n_embd,

                # Keep MTP on the original attention path.
                # This isolates the SAS experiment to the main model.
                block_factory=lambda: TransformerBlock(
                    config,
                    use_moe=False,
                    layer_idx=0,
                    use_sas=False,
                ),

                eps=config.rmsnorm_eps,
            )

    def _main_forward(self, idx):
        """
        Return main-model logits and final hidden states.

        idx:    [B, T]
        logits: [B, T, vocab_size]
        hidden: [B, T, n_embd]
        """

        x = self.token_embedding(idx)

        for block in self.blocks:
            x = block(x)

        hidden = self.final_norm(x)
        logits = self.lm_head(hidden)

        return logits, hidden

    def forward(
        self,
        idx,
        targets=None,
        return_loss_components=False,
    ):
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
        """

        if idx.ndim != 2:
            raise ValueError("idx must have shape [B, T]")

        if idx.size(1) == 0 or idx.size(1) > self.config.block_size:
            raise ValueError("Invalid input sequence length")

        if targets is not None and targets.shape != idx.shape:
            raise ValueError("targets must have the same shape as idx")

        logits, hidden = self._main_forward(idx)

        loss = None
        main_loss = None
        mtp_losses = []

        if targets is not None:

            main_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
            )

            loss = main_loss

            if self.mtp is not None:

                # Reconstruct the original sequence:
                #
                # idx        = [t0, t1, ..., t(T-1)]
                # targets    = [t1, t2, ..., tT]
                # mtp_tokens = [t0, t1, ..., tT]

                mtp_tokens = torch.cat(
                    (idx, targets[:, -1:]),
                    dim=1,
                )

                # Predict tokens[:, 2:] using MTP1.
                mtp_logits = self.mtp(
                    tokens=mtp_tokens,
                    main_hidden=hidden,
                    embedding=self.token_embedding,
                    lm_head=self.lm_head,
                )

                loss, mtp1_loss = mtp_training_loss(
                    mtp_logits=mtp_logits,
                    tokens=mtp_tokens,
                    main_loss=main_loss,
                    mtp_loss_weight=self.config.mtp_loss_weight,
                )

                mtp_losses = [mtp1_loss]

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

        When MTP is enabled:
            1. Main LM predicts one token.
            2. MTP1 predicts the following token.
            3. Both tokens are appended.
        """

        if idx.ndim != 2:
            raise ValueError("idx must have shape [B, T]")

        if temperature <= 0:
            raise ValueError("temperature must be positive")

        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")

        was_training = self.training
        self.eval()

        try:
            generated = 0

            while generated < max_new_tokens:

                context = idx[:, -self.config.block_size:]

                logits, _ = self._main_forward(context)

                # Main model prediction.
                next_logits = logits[:, -1, :].float()
                next_logits = next_logits / temperature

                if top_k is not None and top_k > 0:
                    k = min(int(top_k), next_logits.size(-1))
                    threshold = torch.topk(
                        next_logits,
                        k,
                        dim=-1,
                    ).values[:, -1:]

                    next_logits = next_logits.masked_fill(
                        next_logits < threshold,
                        float("-inf"),
                    )

                probabilities = F.softmax(next_logits, dim=-1)

                main_token = torch.multinomial(
                    probabilities,
                    num_samples=1,
                )

                idx = torch.cat((idx, main_token), dim=1)
                generated += 1

                if self.mtp is None or generated >= max_new_tokens:
                    continue

                # Recompute hidden states for context + sampled token.
                extended = torch.cat(
                    (context, main_token),
                    dim=1,
                )

                extended = extended[:, -self.config.block_size:]

                _, extended_hidden = self._main_forward(extended)

                # Dummy token is a shape placeholder.
                dummy = torch.zeros(
                    (extended.size(0), 1),
                    dtype=torch.long,
                    device=extended.device,
                )

                mtp_tokens = torch.cat(
                    (extended, dummy),
                    dim=1,
                )

                mtp_logits = self.mtp(
                    tokens=mtp_tokens,
                    main_hidden=extended_hidden,
                    embedding=self.token_embedding,
                    lm_head=self.lm_head,
                )

                second_logits = mtp_logits[:, -1, :].float()
                second_logits = second_logits / temperature

                if top_k is not None and top_k > 0:
                    k = min(int(top_k), second_logits.size(-1))
                    threshold = torch.topk(
                        second_logits,
                        k,
                        dim=-1,
                    ).values[:, -1:]

                    second_logits = second_logits.masked_fill(
                        second_logits < threshold,
                        float("-inf"),
                    )

                probabilities = F.softmax(second_logits, dim=-1)

                mtp1_token = torch.multinomial(
                    probabilities,
                    num_samples=1,
                )

                idx = torch.cat((idx, mtp1_token), dim=1)
                generated += 1

        finally:
            self.train(was_training)

        return idx

    @torch.no_grad()
    def update_router_bias(self):
        """
        Update router correction biases once after an optimizer step.
        """

        counts = []

        for block in self.blocks:
            counts.append(block.moe.update_router_bias())

        return counts

    @torch.no_grad()
    def reset_router_stats(self):
        """Clear accumulated expert assignment statistics."""

        for block in self.blocks:
            block.moe.reset_router_stats()

    @torch.no_grad()
    def get_router_stats(self):
        """Return expert assignment counts for every MoE layer."""

        return {
            f"layer_{i}": block.moe.get_router_stats()
            for i, block in enumerate(self.blocks)
        }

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
