import torch
import torch.nn as nn

class MoDRouter(nn.Module):
    """
    Mixture-of-Depths (MoD) Router.
    Decides which tokens should be processed by the current layer's FFN/MoE
    and which tokens should skip it to save compute.
    """
    def __init__(
        self,
        hidden_size: int,
        capacity_factor: float = 0.5,
        use_bias: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.capacity_factor = capacity_factor
        self.use_bias = use_bias
        
        self.linear = nn.Linear(hidden_size, 1, bias=False)
        if self.use_bias:
            self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor):
        """
        Input: x [num_tokens, hidden_size]
        Output: mask [num_tokens] (bool), indices [num_selected] (int64)
        """
        scores = self.linear(x).squeeze(-1)
        if self.use_bias:
            scores = scores + self.bias
            
        num_tokens = x.shape[0]
        k = max(1, int(num_tokens * self.capacity_factor))
        
        # Select top-k tokens to process
        _, indices = torch.topk(scores, k=k, dim=-1)
        
        # Create boolean mask for scattering
        mask = torch.zeros(num_tokens, dtype=torch.bool, device=x.device)
        mask[indices] = True
        
        return mask, indices

    @torch.no_grad()
    def update_bias(self, mask: torch.Tensor, update_rate: float = 0.01):
        """Adjust bias to maintain target capacity factor."""
        if not self.use_bias:
            return
        current_rate = mask.float().mean()
        adjustment = (self.capacity_factor - current_rate) * update_rate
        self.bias.data += adjustment
