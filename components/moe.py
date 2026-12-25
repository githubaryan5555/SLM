import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from .squaredrelu import SquaredReLU
from .router import MoERouter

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

        # Store experts in a ModuleList for compile compatibility
        self.experts = nn.ModuleList([
            SquaredReLU(hidden_size, intermediate_size, bias=False)
            for _ in range(num_experts)
        ])

        if shared_expert:
            si = shared_intermediate_size if shared_intermediate_size else intermediate_size
            self.shared_expert = SquaredReLU(hidden_size, si, bias=False)
        else:
            self.shared_expert = None

        self.register_buffer("pending_expert_counts", torch.zeros(num_experts, dtype=torch.long), persistent=False)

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
        original_shape = x.shape
        original_dtype = x.dtype
        x_flat = x.reshape(-1, self.hidden_size)
        num_tokens = x_flat.size(0)

        weights, indices = self.router(x_flat)

        if track_router_stats:
            with torch.no_grad():
                counts = torch.bincount(indices.reshape(-1), minlength=self.num_experts)
                self.pending_expert_counts.add_(counts.to(device=self.pending_expert_counts.device, dtype=torch.long))

        # OPTIMIZATION: Pre-allocate output in FP32
        output = torch.zeros(num_tokens, self.hidden_size, device=x.device, dtype=torch.float32)
        
        # OPTIMIZATION: Loop over experts but use vectorized masking
        # This is often faster than index_select on T4 because it keeps memory access patterns predictable
        for i in range(self.num_experts):
            expert = self.experts[i]
            
            # Create a boolean mask for tokens assigned to this expert
            # indices is [num_tokens, top_k]. We check if expert 'i' is in the top_k choices.
            mask = (indices == i).any(dim=-1)
            
            if not mask.any():
                continue
                
            # Extract only the relevant tokens
            token_input = x_flat[mask]
            
            # Run the expert (SquaredReLU)
            # Inlined for speed and FP32 stability
            h = expert.up_proj(token_input)
            h = F.relu(h, inplace=True)
            h = h.float().square()
            expert_out = expert.down_proj(h.to(token_input.dtype)).float()
            
            # Get weights for these specific tokens
            # We need to find WHICH position in top_k this expert was chosen at
            # (indices == i) gives [num_tokens, top_k] of booleans
            # weights * (indices == i) gives the weight if chosen, 0 otherwise
            # sum(dim=-1) gets the total weight for this expert for each token
            token_weights = (weights * (indices == i)).sum(dim=-1, keepdim=True)
            chosen_weights = token_weights[mask]
            
            # Accumulate
            output[mask] += expert_out * chosen_weights

        # Shared Expert
        if self.shared_expert is not None:
            h = self.shared_expert.up_proj(x_flat)
            h = F.relu(h, inplace=True)
            h = h.float().square()
            output += self.shared_expert.down_proj(h.to(x_flat.dtype)).float()

        return output.to(dtype=original_dtype).reshape(original_shape)
