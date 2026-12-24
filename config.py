from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class ModelConfig:

    # ============================================================
    # MODEL INFO
    # ============================================================

    model_name: str = "???M"
    model_family: str = "5555LM"
    model_version: str = "0.1test"
    model_description: str = "suffering"

    # ============================================================
    # MODEL VARIABLES
    # ============================================================

    # Tokenizer and sequence
    vocab_size: int = 16384
    block_size: int = 2048

    # Transformer dimensions
    n_layer: int = 6
    n_embd: int = 768
    n_head: int = 8
    n_kv_head: int = 2

    # Attention / RoPE
    rope_base: float = 10000.0
    rope_scaling_factor: float = 1.0
    rope_original_max_seq_len: int = 2048
    rope_beta_fast: int = 32
    rope_beta_slow: int = 1

    # Normalization
    rmsnorm_eps: float = 1e-6

    # General model settings
    dropout: float = 0.0
    bias: bool = False
    weight_tying: bool = True

    # MoE
    num_experts: int = 8
    top_k: int = 2
    expert_intermediate_size: int = 1536
    use_shared_expert: bool = True
    shared_expert_intermediate_size: int = 2048

    # Router
    router_scoring_func: str = "sqrtsoftplus"
    routed_scaling_factor: float = 1.0
    use_expert_bias: bool = True
    router_bias_update_rate: float = 0.025

    # Multi-Token Prediction
    mtp_num_heads: int = 1
    mtp_loss_weight: float = 0.3
    mtp_intermediate_size: int = 2048


     # ============================================================
    # TENSORIZED ENGRAM
    # ============================================================

    use_tensorized_engram: bool = True
    engram_max_order: int = 9
    engram_rank: int = 128
    engram_cpu_offload: bool = True

    
    # ============================================================
    # TRAIN VARIABLES
    # ============================================================

    # Training duration
    max_steps: int = 5000
    warmup_steps: int = 500

    # Batch configuration
    batch_size: int = 8
    gradient_accumulation_steps: int = 1

    # Learning rate
    learning_rate: float = 6e-4
    min_lr: float = 6e-5

    # Optimizer
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1
    eps: float = 1e-8

    # Stability
    grad_clip: float = 1.0

    # Evaluation
    eval_interval: int = 250
    eval_iters: int = 32

    # Logging and checkpointing
    log_interval: int = 10
    save_interval: int = 500

    # Runtime
    seed: int = 67
    device: str = "cuda"
    dtype: str = "float16"
    compile: bool = True

    # Samples
    seed_text_max_tokens: int = 4
    max_tokens: int = 16
    train_samples: int = 8
    val_samples: int = 8

    # ============================================================
    # PATHS
    # ============================================================

    tokenizer_path: Path = Path("tokenizer/tokenizer_8192.json")
    train_path: Path = Path("datasets/train.bin")
    val_path: Path = Path("datasets/val.bin")

    checkpoint_dir: Path = Path("ckpt_out")
    resume_from: Optional[Path] = None
