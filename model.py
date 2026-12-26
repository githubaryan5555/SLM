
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
    from .components.mod_router import MoDRouter
    
except ImportError:
    from config import ModelConfig
    from components.attention import CausalSelfAttention
    from components.moe import MixtureOfExperts
    from components.mtp import SequentialMTP, mtp_training_loss
    from components.rmsnorm import RMSNorm
    from components.rope import RoPE
    from components.squaredrelu import SquaredReLU
    from components.mod_router import MoDRouter


class TransformerBlock(nn.Module):
    """
    Transformer block with optional MoE/Dense SwiGLU FFN
    and optional Mixture-of-Depths (MoD) token skipping.
    
    Main model: MoE (or dense)
    MTP block: Dense SwiGLU
    """

    def __init__(self, config, use_moe=True, layer_idx=0):
        super().__init__()

        self.config = config
        self.use_moe = use_moe
        self.layer_idx = layer_idx
        
        self.use_mod = (getattr(config, 'use_mod', False) and layer_idx >= getattr(config, 'mod_start_layer', 0))

        # --------------------------------------------------
        # Positional Encoding
        # --------------------------------------------------

        head_dim = config.n_embd // config.n_head

        rope = RoPE(
            dim=head_dim,
            original_max_seq_len=config.rope_original_max_seq_len,
            scaling_factor=config.rope_scaling_factor,
            base=config.rope_base,
            beta_fast=config.rope_beta_fast,
            beta_slow=config.rope_beta_slow,
        )

        # --------------------------------------------------
        # Attention
        # --------------------------------------------------

        self.attn = CausalSelfAttention(
            n_embd=config.n_embd,
            n_head=config.n_head,
            n_kv_head=config.n_kv_head,
            rope=rope,
            dropout=config.dropout,
            bias=config.bias,
        )

        # --------------------------------------------------
        # FFN: MoE or Dense
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Normalization
        # --------------------------------------------------

        self.attn_norm = RMSNorm(config.n_embd, config.rmsnorm_eps)
        self.moe_norm = RMSNorm(config.n_embd, config.rmsnorm_eps)

        # --------------------------------------------------
        # MoD Router (optional)
        # --------------------------------------------------

        if self.use_mod:
            self.mod_router = MoDRouter(
                hidden_size=config.n_embd,
                capacity_factor=getattr(config, 'mod_capacity_factor', 0.5),
                use_bias=config.use_expert_bias,
            )

    # ======================================================
    # Forward
    # ======================================================

    def forward(self, x):
        """
        Input:
            x: [batch_size, seq_len, hidden_size]
        Output:
            [batch_size, seq_len, hidden_size]
        """

        # --------------------------------------------------
        # 1. Attention (always computed for causal integrity)
        # --------------------------------------------------

        x = self.attn_norm(x + self.attn(x))

        # --------------------------------------------------
        # 2. MoD Routing: skip FFN for low-priority tokens
        # --------------------------------------------------

        if self.use_mod:
            original_shape = x.shape
            x_flat = x.reshape(-1, self.config.n_embd)

            # Decide which tokens to process
            mask, indices = self.mod_router(x_flat)

            # Keep router balanced during training
            if self.training:
                self.mod_router.update_bias(
                    mask,
                    update_rate=self.config.router_bias_update_rate,
                )

            # Skipped tokens pass through via residual (clone of input)
            x_out_flat = x_flat.clone()

            # NOTE: use mask.any() instead of .item() to avoid torch.compile graph breaks
            if mask.any():
                x_selected = x_flat[indices]

                if self.use_moe:
                    ffn_output = self.moe(
                        x_selected,
                        track_router_stats=self.training,
                    )
                else:
                    ffn_output = self.dense_mlp(x_selected)

                # Apply norm + residual ONLY to processed tokens
                x_out_flat[indices] = self.moe_norm(x_selected + ffn_output)

            return x_out_flat.reshape(original_shape)

        # --------------------------------------------------
        # 3. Standard FFN path (MoD disabled)
        # --------------------------------------------------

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

        self.blocks = nn.ModuleList([
            TransformerBlock(config, use_moe=True, layer_idx=i)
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
                block_factory=lambda: TransformerBlock(config, use_moe=False),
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

                # Keep the existing training.py reporting interface.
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

        MTP1 is used only when another generated token
        is still permitted by max_new_tokens.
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

                # Keep the main-model context within block_size.
                context = idx[:, -self.config.block_size:]

                logits, _ = self._main_forward(context)

                # ------------------------------------------
                # First token: main model prediction
                # ------------------------------------------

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

                # No MTP, or no remaining generation budget.
                if self.mtp is None or generated >= max_new_tokens:
                    continue

                # ------------------------------------------
                # Prepare MTP1 input
                # ------------------------------------------

                # MTP needs main hidden states for the context
                # containing the newly sampled main token.
                extended = torch.cat(
                    (context, main_token),
                    dim=1,
                )

                extended = extended[:, -self.config.block_size:]

                _, extended_hidden = self._main_forward(extended)

                # The dummy token is only a shape placeholder.
                # It is never embedded by MTP because MTP uses
                # tokens[:, 1:-1].
                dummy = torch.zeros(
                    (extended.size(0), 1),
                    dtype=torch.long,
                    device=extended.device,
                )

                mtp_tokens = torch.cat(
                    (extended, dummy),
                    dim=1,
                )

                # ------------------------------------------
                # Second token: MTP1 prediction
                # ------------------------------------------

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

        #if self.mtp is not None:
            #counts.append(self.mtp.block.moe.update_router_bias())

        return counts

    @torch.no_grad()
    def reset_router_stats(self):
        """Clear accumulated expert assignment statistics."""

        for block in self.blocks:
            block.moe.reset_router_stats()

       # if self.mtp is not None:
           # self.mtp.block.moe.reset_router_stats()

    @torch.no_grad()
    def get_router_stats(self):
        """Return expert assignment counts for every MoE layer."""

        stats = {
            f"layer_{i}": block.moe.get_router_stats()
            for i, block in enumerate(self.blocks)
        }

        #if self.mtp is not None:
           # stats["mtp_0"] = self.mtp.block.moe.get_router_stats()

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
