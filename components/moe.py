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

        # 🚀 OPTIMIZATION: Stack expert weights for vectorized batched matmul
        # We initialize these as empty parameters first to ensure correct dtype/device
        self.up_weights = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        self.down_weights = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size))
        
        # Initialize stacked weights from standard SquaredReLU modules
        for i in range(num_experts):
            expert = SquaredReLU(hidden_size, intermediate_size, bias=False)
            
            # Fix: Ensure we map up_proj and down_proj correctly based on their actual shapes
            # SquaredReLU usually has: up_proj [intermediate, hidden] and down_proj [hidden, intermediate] 
            # OR vice versa depending on the 'dim' vs 'hidden_dim' argument order.
            
            up_w = expert.up_proj.weight.data
            down_w = expert.down_proj.weight.data
            
            # If the shapes are transposed compared to our einsum expectations, we transpose them here.
            # Our einsum expects: up_weights [E, H, I] and down_weights [E, I, H]
            
            if up_w.shape == (intermediate_size, hidden_size):
                self.up_weights[i] = up_w.t() # Transpose to [H, I]
            else:
                self.up_weights[i] = up_w     # Already [H, I]
                
            if down_w.shape == (hidden_size, intermediate_size):
                self.down_weights[i] = down_w.t() # Transpose to [I, H]
            else:
                self.down_weights[i] = down_w     # Already [I, H]

        if shared_expert:
            self.shared_expert = SquaredReLU(hidden_size, shared_intermediate_size, bias=False)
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
        x_flat = x.reshape(-1, self.hidden_size)  # [num_tokens, hidden_size]

        weights, indices = self.router(x_flat)  # weights: [num_tokens, top_k], indices: [num_tokens, top_k]

        if track_router_stats:
            with torch.no_grad():
                counts = torch.bincount(indices.reshape(-1), minlength=self.num_experts)
                self.pending_expert_counts.add_(counts.to(device=self.pending_expert_counts.device))

        # 🚀 VECTORIZED EXPERT COMPUTATION (No Python loops)
        # 1. Compute up-projection for ALL experts and ALL tokens at once
        # 'th, ehi -> tei'  => [num_tokens, num_experts, intermediate_size]
        up_output = torch.einsum('th, ehi -> tei', x_flat, self.up_weights)
        
        # 2. Squared ReLU activation
        up_output = F.relu(up_output, inplace=True) ** 2
        
        # 3. Compute down-projection for ALL experts and ALL tokens at once
        # 'tei, eih -> teh' => [num_tokens, num_experts, hidden_size]
        down_output = torch.einsum('tei, eih -> teh', up_output, self.down_weights)

        # 4. Gather only the outputs for the chosen top-k experts
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, self.hidden_size)
        chosen_outputs = torch.gather(down_output, 1, indices_expanded)  # [num_tokens, top_k, hidden_size]

        # 5. Apply routing weights and sum over top_k
        weights_expanded = weights.unsqueeze(-1)  # [num_tokens, top_k, 1]
        routed_output = (chosen_outputs * weights_expanded).sum(dim=1)  # [num_tokens, hidden_size]

        # 6. Add shared expert (unweighted)
        if self.shared_expert is not None:
            shared_output = self.shared_expert(x_flat).float()
            routed_output = routed_output + shared_output

        return routed_output.to(dtype=original_dtype).reshape(original_shape)
