from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelConfig:





   
  
    # ============================================================
    # MODEL VARIABLES
    # ============================================================

    # Tokenizer and sequence
    vocab_size: int = 8192
    block_size: int = 256

    # Transformer dimensions
    n_layer: int = 6
    n_embd: int = 768
    n_head: int = 8
    n_kv_head: int = 4

    # Attention / RoPE
    rope_base: float = 10000.0
    rope_scaling_factor: float = 1.0

    # Normalization
    rmsnorm_eps: float = 1e-6

    # General model settings
    dropout: float = 0.0
    bias: bool = False

    # MoE
    num_experts: int = 16
    top_k: int = 2
    expert_intermediate_size: int = 512
    use_shared_expert: bool = True
    shared_expert_intermediate_size: int = 512

    # Router
    router_scoring_func: str = "sqrtsoftplus"
    routed_scaling_factor: float = 1.0
    use_expert_bias: bool = True
    router_bias_update_rate: float = 0.001

    # Multi-Token Prediction
    mtp_num_heads: int = 0
    mtp_loss_weight: float = 0.3


    # ============================================================
    # TRAIN VARIABLES
    # ============================================================

    # Training duration
    max_steps: int = 5000
    warmup_steps: int = 500

    # Batch configuration
    batch_size: int = 128
    gradient_accumulation_steps: int = 32

    # Learning rate
    learning_rate: float = 3e-4
    min_lr: float = 3e-5

    # Optimizer
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.1
    eps: float = 1e-8

    # Stability
    grad_clip: float = 1.0

    # Evaluation
    eval_interval: int = 250
    eval_iters: int = 32

    # Runtime
    seed: int = 67
    device: str = "cuda"
    dtype: str = "float16"
    compile: bool = True


    # ============================================================
    # PATHS
    # ============================================================

    tokenizer_path: Path = Path("tokenizer/tokenizer_8192.json")
    train_path: Path = Path("datasets/train.bin")
    val_path: Path = Path("datasets/val.bin")

    checkpoint_dir: Path = Path("ckpt_out")
