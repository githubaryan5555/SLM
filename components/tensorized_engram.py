import torch
import torch.nn as nn
try:
    disable_compile = torch.compiler.disable
except AttributeError:
    disable_compile = torch._dynamo.disable



class _CPUParameterStore(nn.Module):
    """
    Keeps factor parameters in CPU RAM even when the parent
    model is moved to CUDA.
    """

    def __init__(self, shape):
        super().__init__()

        self.weight = nn.Parameter(torch.empty(shape))
        nn.init.normal_(self.weight, mean=0.0, std=1.0)

    def _apply(self, fn, recurse=True):
        # Do not move this parameter when model.to(device) is called.
        return self


class TensorizedEngram(nn.Module):
    """
    CPU-offloaded CP-style tensorized n-gram memory.

    Orders:
        2 through max_order.

    Factor table:
        [max_order - 1, table_size, rank]

    Each n-gram is represented by elementwise multiplication
    of its retrieved rank-dimensional token factors.

    CPU offloading:
        Factor tables, lookup, and composition stay in RAM.
        Only the combined rank-dimensional representation
        is transferred to the Transformer device.
    """

    def __init__(
        self,
        vocab_size,
        hidden_size,
        max_order=9,
        rank=128,
        cpu_offload=True,
        table_size=2048,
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

        # --------------------------------------------------
        # FACTOR TABLES
        # --------------------------------------------------

        factor_shape = (
            self.max_order,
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

        # --------------------------------------------------
        # OUTPUT PROJECTION
        # --------------------------------------------------

        self.output_projection = nn.Linear(
            self.rank,
            self.hidden_size,
            bias=False,
        )

        nn.init.normal_(
            self.output_projection.weight,
            mean=0.0,
            std=0.02,
        )

        # --------------------------------------------------
        # CONTEXT-DEPENDENT ORDER GATE
        # --------------------------------------------------

        self.gate = nn.Linear(
            self.hidden_size,
            self.num_orders,
            bias=True,
        )

        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

        # Fixed deterministic hash constants.
        self.hash_multipliers = tuple(
            104729 + i * 13007
            for i in range(self.max_order)
        )

        self.hash_offsets = tuple(
            15485863 + i * 32452843
            for i in range(self.max_order)
        )

    @property
    def factors(self):
        if self.cpu_offload:
            return self.cpu_factor_store.weight

        return self.factor_table

    def _hash(self, tokens, position):
        multiplier = self.hash_multipliers[position]
        offset = self.hash_offsets[position]

        return (
            tokens * multiplier + offset
        ).remainder(self.table_size).long()

    @staticmethod
    def _normalize_factor(factor):
        eps = 1e-6

        norm = (
            factor.square()
            .mean(dim=-1, keepdim=True)
            .add(eps)
            .rsqrt()
        )

        return factor * norm

    def _compose_order(self, tokens, order, factor_table):
        """
        tokens: [B, T]
        result: [B, T, rank]

        At position t, the n-gram ends at token t.
        No future token is accessed.
        """

        batch_size, seq_len = tokens.shape
        device = tokens.device

        composed = torch.ones(
            batch_size,
            seq_len,
            self.rank,
            dtype=factor_table.dtype,
            device=device,
        )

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

        # Incomplete n-grams at the beginning are disabled.
        valid = torch.arange(
            seq_len,
            device=device,
        ) >= (order - 1)

        return composed * valid.view(1, seq_len, 1)

    @disable_compile
    def forward(self, token_ids, hidden_states):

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
                "token_ids and hidden_states must share a device"
            )

        if token_ids.numel() == 0:
            return hidden_states

        if token_ids.min().item() < 0:
            raise ValueError("Negative token ID")

        if token_ids.max().item() >= self.vocab_size:
            raise ValueError("Token ID exceeds vocabulary size")

        batch_size, seq_len = token_ids.shape

        factor_table = self.factors
        factor_device = factor_table.device

        # Transfer token IDs to the factor-table device.
        tokens = token_ids.detach().to(
            device=factor_device,
            dtype=torch.long,
        )

        # Calculate context-dependent gates on the model device.
        gates = torch.sigmoid(
            self.gate(hidden_states)
        )

        # Move the small gate tensor to the factor device.
        gates = gates.to(
            device=factor_device,
            dtype=factor_table.dtype,
        )

        # Compose and combine all orders on the factor device.
        combined = torch.zeros(
            batch_size,
            seq_len,
            self.rank,
            device=factor_device,
            dtype=factor_table.dtype,
        )

        for order in range(2, self.max_order + 1):

            order_index = order - 2

            composed = self._compose_order(
                tokens,
                order,
                factor_table,
            )

            order_gate = gates[
                :, :, order_index:order_index + 1
            ]

            combined = combined + composed * order_gate

        # Only one rank-dimensional tensor is transferred.
        combined = combined.to(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

        memory = self.output_projection(combined)

        return hidden_states + memory

    def parameter_count(self):
        return sum(
            p.numel()
            for p in self.parameters()
        )

    def factor_parameter_count(self):
        return self.factors.numel()
