import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from .squaredrelu import SquaredReLU
from .router import MoERouter

class SquaredReLUExpert(nn.Module):
    """Wrapper to maintain compatibility with existing initialization."""
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.mlp = SquaredReLU(dim=hidden_size, hidden_dim=intermediate_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)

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

        if hidden_size <= 0 or intermediate_size <= 0 or num_experts <= 0:
            raise ValueError("Sizes must be positive")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        if shared_intermediate_size is None:
            shared_intermediate_size = intermediate_size

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.bias_update_rate = bias_update_rate

        self.router = MoERouter(
            hidden_size=hidden_size,
            num_experts=num_experts,
            top_k=top_k,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            use_expert_bias=use_expert_bias,
        )

        self.experts = nn.ModuleList([
            SquaredReLUExpert(hidden_size=hidden_size, intermediate_size=intermediate_size)
            for _ in range(num_experts)
        ])

        if shared_expert:
            self.shared_expert = SquaredReLUExpert(hidden_size=hidden_size, intermediate_size=shared_intermediate_size)
        else:
            self.shared_expert = None

        self.register_buffer(
            "pending_expert_counts",
            torch.zeros(num_experts, dtype=torch.long),
            persistent=False,
        )

    @torch.no_grad()
    def reset_router_stats(self):
        self.pending_expert_counts.zero_()

    @torch.no_grad()
    def get_router_stats(self):
        return self.pending_expert_counts.clone()

    @torch.no_grad()
    def update_router_bias(self):
        counts = self.pending_expert_counts.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        self.router.update_bias(expert_counts=counts, update_rate=self.bias_update_rate)
        self.reset_router_stats()
        return counts

    def forward(self, x: torch.Tensor, track_router_stats: bool = True) -> torch.Tensor:
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected hidden dimension {self.hidden_size}, got {x.shape[-1]}")

        original_shape = x.shape
        original_dtype = x.dtype
        x_flat = x.reshape(-1, self.hidden_size)

        weights, indices = self.router(x_flat)

        if track_router_stats:
            with torch.no_grad():
                counts = torch.bincount(indices.reshape(-1), minlength=self.num_experts)
                self.pending_expert_counts.add_(counts.to(device=self.pending_expert_counts.device, dtype=torch.long))

        # FP32 accumulator for stable gradient flow
        output = torch.zeros_like(x_flat, dtype=torch.float32)
        
        for expert_id, expert in enumerate(self.experts):
            # 1. Fast, compile-friendly boolean mask (replaces torch.where)
            expert_mask = (indices == expert_id)
            mask = expert_mask.any(dim=-1)
            
            if not mask.any():
                continue
                
            expert_input = x_flat[mask]
            
            # 2. Inlined SquaredReLU: saves function call overhead and ensures FP32 stability
            h = expert.mlp.up_proj(expert_input)
            h = F.relu(h, inplace=True)      # inplace=True saves VRAM
            h = h.float().square()           # FP32 square prevents float16 underflow/overflow
            expert_output = expert.mlp.down_proj(h.to(expert_input.dtype)).float()
            
            # 3. Vectorized weight gathering
            # expert_mask is [num_tokens, top_k], weights is [num_tokens, top_k]
            # Multiplying them zeroes out weights for experts not chosen at this top_k position
            token_weights = (weights * expert_mask).sum(dim=-1, keepdim=True)
            chosen_weights = token_weights[mask]
            
            # 4. Accumulate
            output = output.index_add(0, mask.nonzero(as_tuple=True)[0], expert_output * chosen_weights)
            
        # Shared expert (also inlined for maximum speed)
        if self.shared_expert is not None:
            h = self.shared_expert.mlp.up_proj(x_flat)
            h = F.relu(h, inplace=True)
            h = h.float().square()
            output = output + self.shared_expert.mlp.down_proj(h.to(x_flat.dtype)).float()

        return output.to(dtype=original_dtype).reshape(original_shape)
