import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CPUParameterStore(nn.Module):
    """
    Holds trainable parameters in CPU RAM.

    The override prevents model.to("cuda") from moving
    the factor table to GPU.
    """

    def __init__(self, shape):
        super().__init__()

        self.weight = nn.Parameter(torch.empty(shape))
        nn.init.normal_(self.weight, mean=0.0, std=1.0)

    def _apply(self, fn, recurse=True):
        # Intentionally keep this parameter on CPU.
        return self


class TensorizedEngram(nn.Module):
    """
    CP-style tensorized n-gram memory.

    Orders:
        2, 3, ..., max_order

    Factorization:
        Each token retrieves a rank-dimensional factor.
        Factors are multiplied elementwise to compose an n-gram.

    CPU offload:
        Factor tables remain in CPU RAM.
        Composition occurs on CPU.
        Only composed rank-dimensional vectors are transferred
        to the device containing the Transformer hidden states.
    """

    def __init__(
        self,
        vocab_size,
        hidden_size,
        max_order=9,
        rank=128,
        cpu_offload=True,
        table_size=2048,
        dropout=0.0,
    ):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

        if max_order < 2:
            raise ValueError("max_order must be at least 2")

        if rank <= 0:
            raise ValueError("rank must be positive")

        if table_size <= 0:
            raise ValueError("table_size must be positive")

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.max_order = int(max_order)
        self.rank = int(rank)
        self.table_size = int(table_size)
        self.cpu_offload = bool(cpu_offload)

        self.num_orders = self.max_order - 1

        # ----------------------------------------------------
        # CP FACTOR TABLES
        # ----------------------------------------------------
        #
        # Shape:
        # [max_order - 1, table_size, rank]
        #
        # The first dimension identifies the relative
        # position inside an n-gram.
        #
        # Different n-gram orders reuse these factors.
        #
        factor_shape = (
            self.num_orders,
            self.table_size,
            self.rank,
        )

        if self.cpu_offload:
            self.cpu_factor_store = _CPUParameterStore(
                factor_shape
            )
            self.register_parameter("factor_table", None)
        else:
            self.cpu_factor_store = None

            self.factor_table = nn.Parameter(
                torch.empty(factor_shape)
            )
            nn.init.normal_(
                self.factor_table,
                mean=0.0,
                std=1.0,
            )

        # ----------------------------------------------------
        # ORDER-SPECIFIC OUTPUT PROJECTIONS
        # ----------------------------------------------------

        self.order_projections = nn.ModuleList([
            nn.Linear(
                self.rank,
                self.hidden_size,
                bias=False,
            )
            for _ in range(self.num_orders)
        ])

        for projection in self.order_projections:
            nn.init.normal_(
                projection.weight,
                mean=0.0,
                std=0.02,
            )

        # ----------------------------------------------------
        # CONTEXT-DEPENDENT ORDER GATE
        # ----------------------------------------------------

        self.gate = nn.Linear(
            self.hidden_size,
            self.num_orders,
            bias=True,
        )

        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

        self.dropout = nn.Dropout(float(dropout))

        # Fixed deterministic hash constants.
        self.hash_multipliers = tuple(
            104729 + (i * 13007)
            for i in range(self.num_orders)
        )

        self.hash_offsets = tuple(
            15485863 + (i * 32452843)
            for i in range(self.num_orders)
        )

    @property
    def factors(self):
        if self.cpu_offload:
            return self.cpu_factor_store.weight

        return self.factor_table

    def _hash(self, tokens, position):
        """
        Deterministic integer hash.

        tokens: [B, T], CPU int64
        """

        multiplier = self.hash_multipliers[position]
        offset = self.hash_offsets[position]

        hashed = (
            tokens * multiplier + offset
        ) % self.table_size

        return hashed.long()

    @staticmethod
    def _normalize_factor(factor):
        """
        Normalize each retrieved factor vector.

        Keeps multiplicative composition numerically
        better behaved across longer n-grams.
        """

        eps = 1e-6

        norm = factor.square().mean(
            dim=-1,
            keepdim=True,
        ).add(eps).rsqrt()

        return factor * norm

    def _compose_order(self, tokens, order, factor_table):
        """
        Compose one n-gram order.

        tokens: [B, T], CPU
        output: [B, T, rank], CPU

        At position t, the n-gram ends at token t.
        Positions without enough preceding context are zero.
        """

        batch_size, seq_len = tokens.shape

        composed = torch.ones(
            batch_size,
            seq_len,
            self.rank,
            dtype=factor_table.dtype,
            device="cpu",
        )

        # For an order-n n-gram, collect n tokens ending at t.
        for position in range(order):

            shift = order - 1 - position

            shifted = torch.zeros_like(tokens)

            if shift == 0:
                shifted.copy_(tokens)
            elif shift < seq_len:
                shifted[:, shift:] = tokens[:, :-shift]

            indices = self._hash(
                shifted,
                position,
            )

            selected = factor_table[position].index_select(
                0,
                indices.reshape(-1),
            )

            selected = selected.view(
                batch_size,
                seq_len,
                self.rank,
            )

            selected = self._normalize_factor(selected)

            composed = composed * selected

        # Do not use incomplete n-grams at the beginning.
        valid = torch.arange(seq_len) >= (order - 1)

        composed = composed * valid.view(
            1,
            seq_len,
            1,
        )

        return composed

    def forward(self, token_ids, hidden_states):
        """
        token_ids:     [B, T]
        hidden_states: [B, T, hidden_size]

        Returns:
            hidden_states + gated Engram memory
        """

        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [B, T]")

        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [B, T, H]"
            )

        if token_ids.shape != hidden_states.shape[:2]:
            raise ValueError(
                "token_ids and hidden_states dimensions do not match"
            )

        if hidden_states.size(-1) != self.hidden_size:
            raise ValueError("Incorrect hidden dimension")

        if token_ids.device != hidden_states.device:
            raise ValueError(
                "token_ids and hidden_states must be on the same device"
            )

        if token_ids.numel() > 0:
            if token_ids.min().item() < 0:
                raise ValueError("Negative token ID")

            if token_ids.max().item() >= self.vocab_size:
                raise ValueError("Token ID exceeds vocabulary size")

        batch_size, seq_len = token_ids.shape

        if seq_len == 0:
            return hidden_states

        # CPU factor lookup requires CPU token IDs.
        # This transfer is differentiable only with respect
        # to factors, which is exactly what we need.
        tokens_cpu = token_ids.detach().to(
            device="cpu",
            dtype=torch.long,
        )

        factor_table = self.factors

        # The composed memory is transferred to the hidden
        # state's device before its output projection.
        memory = torch.zeros_like(hidden_states)

        # Context-dependent gate for each order.
        gates = torch.sigmoid(
            self.gate(hidden_states)
        )

        for order in range(2, self.max_order + 1):

            order_index = order - 2

            composed_cpu = self._compose_order(
                tokens_cpu,
                order,
                factor_table,
            )

            composed = composed_cpu.to(
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )

            projected = self.order_projections[
                order_index
            ](composed)

            order_gate = gates[
                :, :, order_index:order_index + 1
            ]

            memory = memory + order_gate * projected

        return hidden_states + self.dropout(memory)

    def parameter_count(self):
        return sum(
            parameter.numel()
            for parameter in self.parameters()
        )

    def factor_parameter_count(self):
        return self.factors.numel()
