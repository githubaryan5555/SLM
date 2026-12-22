
"""
SLM training entry point.

Run from the repository root:
    python train.py

Resume:
    python train.py --resume ckpt_out/5555LM_???M_0000500.pt

Requirements:
    pip install torch numpy tokenizers
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from config import ModelConfig
from model import build_model


# ============================================================
# GENERAL UTILITIES
# ============================================================

def config_to_dict(config: ModelConfig) -> dict[str, Any]:
    result = asdict(config)

    for key, value in list(result.items()):
        if isinstance(value, Path):
            result[key] = str(value)

    return result


def safe_filename(value: str) -> str:
    value = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        str(value),
    ).strip("._")

    return value or "model"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(config: ModelConfig) -> torch.device:
    device = torch.device(config.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    return device


def get_amp_settings(config, device):
    aliases = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }

    name = str(config.dtype).lower()

    if name not in aliases:
        raise ValueError(f"Unsupported dtype: {config.dtype}")

    dtype = aliases[name]

    amp_enabled = (
        device.type == "cuda" and dtype != torch.float32
    ) or (
        device.type == "cpu" and dtype == torch.bfloat16
    )

    scaler_enabled = (
        device.type == "cuda" and dtype == torch.float16
    )

    return dtype, amp_enabled, scaler_enabled


def autocast_context(device, dtype, enabled):
    return torch.autocast(
        device_type=device.type,
        dtype=dtype,
        enabled=enabled,
    )


def cuda_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_lr(step: int, config: ModelConfig) -> float:
    peak = float(config.learning_rate)
    floor = float(config.min_lr)

    if config.warmup_steps > 0 and step < config.warmup_steps:
        return peak * (step + 1) / config.warmup_steps

    decay_steps = max(
        1,
        int(config.max_steps) - int(config.warmup_steps),
    )

    elapsed = min(
        max(0, step - int(config.warmup_steps)),
        decay_steps,
    )

    ratio = elapsed / decay_steps
    coefficient = 0.5 * (1.0 + math.cos(math.pi * ratio))

    return floor + coefficient * (peak - floor)


# ============================================================
# SEQUENTIAL UINT16 DATASET
# ============================================================

class SequentialTokenDataset:

    def __init__(self, path: Path, block_size: int):
        self.path = Path(path)

        if not self.path.is_file():
            raise FileNotFoundError(f"Dataset not found: {self.path}")

        if self.path.stat().st_size % 2:
            raise ValueError(
                f"{self.path} is not a valid uint16 dataset."
            )

        self.data = np.memmap(
            self.path,
            dtype=np.uint16,
            mode="r",
        )

        self.length = int(self.data.size)
        self.block_size = int(block_size)
        self.stride = self.block_size + 1

        if self.length <= self.stride:
            raise ValueError(
                f"Dataset too small: {self.length} tokens."
            )

        self.last_start = self.length - self.stride

    def batch(self, batch_size, cursor, device):
        batch_size = int(batch_size)

        cursor = int(cursor) % (self.last_start + 1)

        starts = (
            cursor
            + np.arange(batch_size, dtype=np.int64) * self.stride
        )

        starts %= self.last_start + 1

        offsets = np.arange(self.stride, dtype=np.int64)

        positions = starts[:, None] + offsets[None, :]
        positions %= self.length

        tokens = np.asarray(
            self.data[positions],
            dtype=np.int64,
        )

        tokens = torch.from_numpy(tokens)

        x = tokens[:, :-1].contiguous().to(
            device=device,
            dtype=torch.long,
        )

        y = tokens[:, 1:].contiguous().to(
            device=device,
            dtype=torch.long,
        )

        next_cursor = (
            cursor + batch_size * self.stride
        ) % (self.last_start + 1)

        return x, y, int(next_cursor)

    def prompt(self, start: int, length: int):
        length = max(
            1,
            min(int(length), self.length - 1),
        )

        start = int(start) % self.length

        positions = (
            start + np.arange(length, dtype=np.int64)
        ) % self.length

        return np.asarray(
            self.data[positions],
            dtype=np.int64,
        ).tolist()


# ============================================================
# LOSS REPORTING
# ============================================================

def mean_loss_dict(rows, mtp_heads):
    if not rows:
        return {
            "total": float("nan"),
            "main": float("nan"),
            "mtp": [],
        }

    result = {
        "total": sum(r["total"] for r in rows) / len(rows),
        "main": sum(r["main"] for r in rows) / len(rows),
        "mtp": [],
    }

    for head in range(mtp_heads):
        key = f"mtp{head + 1}"

        result["mtp"].append(
            sum(r[key] for r in rows) / len(rows)
        )

    return result


def format_losses(prefix, losses, mtp_heads):
    result = (
        f"{prefix} total={losses['total']:.4f} "
        f"main={losses['main']:.4f}"
    )

    for i in range(mtp_heads):
        result += f" mtp{i + 1}={losses['mtp'][i]:.4f}"

    return result


@torch.no_grad()
def evaluate(
    model,
    dataset,
    cursor,
    config,
    device,
    amp_dtype,
    amp_enabled,
):
    was_training = model.training
    model.eval()

    rows = []
    current_cursor = int(cursor)

    try:
        for _ in range(int(config.eval_iters)):
            x, y, current_cursor = dataset.batch(
                config.batch_size,
                current_cursor,
                device,
            )

            with autocast_context(
                device,
                amp_dtype,
                amp_enabled,
            ):
                _, loss, details = model(
                    x,
                    y,
                    return_loss_components=True,
                )

            row = {
                "total": float(loss.detach().float().item()),
                "main": float(
                    details["main"].detach().float().item()
                ),
            }

            for i, value in enumerate(details["mtp"]):
                row[f"mtp{i + 1}"] = float(
                    value.detach().float().item()
                )

            rows.append(row)

    finally:
        model.train(was_training)

    return (
        mean_loss_dict(rows, int(config.mtp_num_heads)),
        current_cursor,
    )


# ============================================================
# MOE ROUTING REPORTING
# ============================================================

def collect_router_window(model, window):
    stats = model.get_router_stats()

    for name, counts in stats.items():
        counts = counts.detach().to(
            device="cpu",
            dtype=torch.float64,
        )

        if name not in window:
            window[name] = counts.clone()
        else:
            window[name] += counts


def router_summary(window, num_experts):
    if not window:
        return "MoE=n/a"

    cvs = []
    max_shares = []
    active_fractions = []

    for counts in window.values():
        total = float(counts.sum().item())

        if total <= 0:
            continue

        mean = total / max(1, num_experts)

        std = float(
            torch.sqrt(
                torch.mean((counts - mean) ** 2)
            ).item()
        )

        cv = std / mean if mean > 0 else 0.0

        cvs.append(cv)
        max_shares.append(
            float(counts.max().item()) / total
        )

        active_fractions.append(
            float((counts > 0).sum().item()) / num_experts
        )

    if not cvs:
        return "MoE=no assignments"

    mean_cv = sum(cvs) / len(cvs)
    worst_cv = max(cvs)
    max_share = max(max_shares)
    active = sum(active_fractions) / len(active_fractions)

    if worst_cv < 0.25:
        label = "balanced"
    elif worst_cv < 0.75:
        label = "moderate-skew"
    else:
        label = "uneven"

    return (
        f"MoE={label} "
        f"CV(avg/worst)={mean_cv:.2f}/{worst_cv:.2f} "
        f"peak={100 * max_share:.1f}% "
        f"active={100 * active:.0f}%"
    )


# ============================================================
# CHECKPOINTING
# ============================================================

def checkpoint_name(config, step):
    family = safe_filename(config.model_family)
    name = safe_filename(config.model_name)

    return f"{family}_{name}_{int(step):07d}.pt"


def rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(state):
    if not state:
        return

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    step,
    train_cursor,
    val_cursor,
    best_val,
    config,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "format_version": 1,
        "step": int(step),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "train_cursor": int(train_cursor),
        "val_cursor": int(val_cursor),
        "best_val_loss": float(best_val),
        "config": config_to_dict(config),
        "rng": rng_state(),
    }

    temporary = path.with_name(path.name + ".tmp")

    torch.save(checkpoint, temporary)
    os.replace(temporary, path)

    print(
        f"[SAVE] {path} | step={step:,}",
        flush=True,
    )


def load_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    device,
):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Resume checkpoint not found: {path}"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location=device,
        )

    required = {
        "step",
        "model",
        "optimizer",
        "train_cursor",
        "val_cursor",
        "config",
        "rng",
    }

    missing = required.difference(checkpoint)

    if missing:
        raise RuntimeError(
            f"Incomplete checkpoint. Missing: {sorted(missing)}"
        )

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    optimizer.load_state_dict(checkpoint["optimizer"])

    if "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])

    restore_rng_state(checkpoint["rng"])

    return (
        int(checkpoint["step"]),
        int(checkpoint["train_cursor"]),
        int(checkpoint["val_cursor"]),
        float(checkpoint.get("best_val_loss", float("inf"))),
        checkpoint.get("config", {}),
    )


# ============================================================
# GENERATION
# ============================================================

def sample_token(logits, temperature=0.8, top_k=40):
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    logits = logits.float() / temperature

    if top_k is not None and int(top_k) > 0:
        k = min(int(top_k), logits.size(-1))

        threshold = torch.topk(
            logits,
            k,
            dim=-1,
        ).values[:, -1:]

        logits = logits.masked_fill(
            logits < threshold,
            float("-inf"),
        )

    probabilities = F.softmax(logits, dim=-1)

    return torch.multinomial(
        probabilities,
        num_samples=1,
    )


@torch.no_grad()
def generate_sample(
    model,
    prompt_ids,
    max_new_tokens,
    config,
    device,
    amp_dtype,
    amp_enabled,
    temperature=0.8,
    top_k=40,
):
    """
    Generate using one main prediction and one MTP1 prediction.

    Statistics are measured independently for this sequence.

    main_forward:
        Calls through the main Transformer.

    mtp_forward:
        Calls through the MTP Transformer block.

    total_forward:
        main_forward + mtp_forward.
    """

    was_training = model.training
    model.eval()

    idx = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )

    mtp_enabled = (
        model.mtp is not None
        and int(config.mtp_num_heads) == 1
    )

    stats = {
        "main_forward": 0,
        "mtp_forward": 0,
        "mtp_tokens": 0,
        "main_tokens": 0,
        "generated_tokens": 0,
        "seconds": 0.0,
        "tokens_per_second": 0.0,
    }

    cuda_sync(device)
    start_time = time.perf_counter()

    try:
        generated = 0

        while generated < int(max_new_tokens):
            context = idx[:, -int(config.block_size):]

            # ----------------------------------------------
            # Main model prediction
            # ----------------------------------------------

            with autocast_context(
                device,
                amp_dtype,
                amp_enabled,
            ):
                logits, _ = model(context)

            stats["main_forward"] += 1

            first = sample_token(
                logits[:, -1, :],
                temperature,
                top_k,
            )

            idx = torch.cat(
                (idx, first),
                dim=1,
            )

            generated += 1
            stats["main_tokens"] += 1

            # No MTP, or no room for another generated token.
            if not mtp_enabled or generated >= int(max_new_tokens):
                continue

            # ----------------------------------------------
            # Recompute main hidden states with first token
            # ----------------------------------------------

            extended = torch.cat(
                (context, first),
                dim=1,
            )

            extended = extended[:, -int(config.block_size):]

            with autocast_context(
                device,
                amp_dtype,
                amp_enabled,
            ):
                hidden = model.token_embedding(extended)

                for block in model.blocks:
                    hidden = block(hidden)

                hidden = model.final_norm(hidden)

            stats["main_forward"] += 1

            # MTP uses tokens[:, 1:-1].
            # The dummy is only a trailing shape placeholder.
            dummy = torch.zeros(
                (extended.size(0), 1),
                dtype=torch.long,
                device=device,
            )

            mtp_tokens = torch.cat(
                (extended, dummy),
                dim=1,
            )

            # ----------------------------------------------
            # MTP1 prediction
            # ----------------------------------------------

            with autocast_context(
                device,
                amp_dtype,
                amp_enabled,
            ):
                mtp_logits = model.mtp(
                    tokens=mtp_tokens,
                    main_hidden=hidden,
                    embedding=model.token_embedding,
                    lm_head=model.lm_head,
                )

            stats["mtp_forward"] += 1

            # Current SequentialMTP returns a single tensor:
            # [batch, sequence, vocabulary].
            second_logits = mtp_logits[:, -1, :]

            second = sample_token(
                second_logits,
                temperature,
                top_k,
            )

            idx = torch.cat(
                (idx, second),
                dim=1,
            )

            generated += 1
            stats["mtp_tokens"] += 1

    finally:
        cuda_sync(device)

        stats["seconds"] = (
            time.perf_counter() - start_time
        )

        stats["generated_tokens"] = generated

        stats["tokens_per_second"] = (
            generated / max(stats["seconds"], 1e-9)
        )

        model.train(was_training)

    stats["total_forward"] = (
        stats["main_forward"] + stats["mtp_forward"]
    )

    return idx[0].tolist(), stats


@torch.no_grad()
def print_samples(
    model,
    tokenizer,
    train_data,
    val_data,
    train_cursor,
    val_cursor,
    config,
    device,
    amp_dtype,
    amp_enabled,
):
    was_training = model.training
    model.eval()

    prompt_len = max(
        1,
        int(config.seed_text_max_tokens),
    )

    max_new = max(
        0,
        int(config.max_tokens),
    )

    print("\n" + "=" * 96)
    print(
        f"SAMPLES | MTP enabled={model.mtp is not None} "
        f"| MTP heads={config.mtp_num_heads} "
        f"| prompt={prompt_len} tokens "
        f"| maximum new tokens={max_new}"
    )
    print("=" * 96)

    # Sampling must not change the RNG state used by training.
    saved_rng = rng_state()

    try:
        for label, dataset, cursor, count in (
            (
                "TRAIN",
                train_data,
                train_cursor,
                int(config.train_samples),
            ),
            (
                "VAL",
                val_data,
                val_cursor,
                int(config.val_samples),
            ),
        ):
            for sample_index in range(max(0, count)):
                start = (
                    cursor
                    + sample_index * max(1, prompt_len * 31)
                ) % dataset.length

                prompt = dataset.prompt(
                    start,
                    prompt_len,
                )

                output, stats = generate_sample(
                    model=model,
                    prompt_ids=prompt,
                    max_new_tokens=max_new,
                    config=config,
                    device=device,
                    amp_dtype=amp_dtype,
                    amp_enabled=amp_enabled,
                )

                prompt_text = tokenizer.decode(
                    prompt,
                    skip_special_tokens=True,
                )

                generated_text = tokenizer.decode(
                    output[len(prompt):],
                    skip_special_tokens=True,
                )

                print(f"[{label} {sample_index + 1}]")
                print(f"  prompt:    {prompt_text!r}")
                print(f"  generated: {generated_text!r}")

                print(
                    f"  time={stats['seconds']:.3f}s "
                    f"| state
# ---------------------------------------------------------------------------

def checkpoint_name(config: ModelConfig, step: int) -> str:
    family = safe_filename(config.model_family)
    name = safe_filename(config.model_name)
    return f"{family}_{name}_{int(step):07d}.pt"


def rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scaler,
    step,
    train_cursor,
    val_cursor,
    best_val,
    config,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "format_version": 1,
        "step": int(step),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "train_cursor": int(train_cursor),
        "val_cursor": int(val_cursor),
        "best_val_loss": float(best_val),
        "config": config_to_dict(config),
        "rng": rng_state(),
    }

    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)
    print(f"[SAVE] {path} | step={step:,}", flush=True)


def load_checkpoint(
    path: Path,
    model,
    optimizer,
    scaler,
    device,
):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")

    # Explicit weights_only=False is needed because the checkpoint contains
    # Python/NumPy RNG state and a configuration dictionary.
    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    required = {
        "step", "model", "optimizer", "train_cursor",
        "val_cursor", "config", "rng",
    }
    missing = required.difference(checkpoint)
    if missing:
        raise RuntimeError(
            f"Checkpoint is incomplete; missing keys: {sorted(missing)}"
        )

    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])

    if "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])

    restore_rng_state(checkpoint["rng"])

    return (
        int(checkpoint["step"]),
        int(checkpoint["train_cursor"]),
        int(checkpoint["val_cursor"]),
        float(checkpoint.get("best_val_loss", float("inf"))),
        checkpoint.get("config", {}),
    )


# ---------------------------------------------------------------------------
# MTP-aware sample generation
# ---------------------------------------------------------------------------

def sample_token(logits, temperature: float, top_k: int | None):
    logits = logits.float()

    if temperature <= 0:
        raise ValueError("Generation temperature must be positive.")

    logits = logits / temperature

    if top_k is not None and int(top_k) > 0:
        k = min(int(top_k), logits.size(-1))
        threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    probabilities = F.softmax(logits, dim=-1)
    return torch.multinomial(probabilities, num_samples=1)


@torch.no_grad()
def generate_sample(
    model,
    prompt_ids,
    max_new_tokens,
    config,
    device,
    amp_dtype,
    amp_enabled,
    temperature=0.8,
    top_k=40,
):
    """
    MTP-enabled generation drafts two tokens per cycle:
      1. Main LM head predicts the first token.
      2. The deepest sequential MTP head predicts the following token,
         conditioned on the first sampled token.

    The MTP architecture is trained with a one-token look-ahead embedding.
    At inference, the sampled main token supplies that embedding. A dummy
    trailing token is only a shape placeholder; it is never emitted.
    """
    was_training = model.training
    model.eval()

    idx = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )

    mtp_enabled = (
        model.mtp is not None and int(config.mtp_num_heads) > 0
    )

    try:
        generated = 0
        while generated < int(max_new_tokens):
            context = idx[:, -int(config.block_size):]

            with autocast_context(device, amp_dtype, amp_enabled):
                logits, _ = model(context)

            first = sample_token(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
            )
            idx = torch.cat((idx, first), dim=1)
            generated += 1

            if not mtp_enabled or generated >= int(max_new_tokens):
                continue

            # Recompute hidden states for context + first drafted token.
            # Keep the sequence within block_size: the main prediction above
            # may have used a full block_size context.
            extended = torch.cat((context, first), dim=1)
            extended = extended[:, -int(config.block_size):]

            with autocast_context(device, amp_dtype, amp_enabled):
                hidden = model.token_embedding(extended)
                for block in model.blocks:
                    hidden = block(hidden)
                hidden = model.final_norm(hidden)

                # The final dummy token is not used as an input embedding:
                # MTP slices tokens[:, 1:-1]. It exists only as the target
                # position for the final MTP logits.
                dummy = torch.zeros(
                    (extended.size(0), 1),
                    dtype=torch.long,
                    device=device,
                )
                mtp_tokens = torch.cat((extended, dummy), dim=1)

                mtp_logits = model.mtp(
                    tokens=mtp_tokens,
                    main_hidden=hidden,
                    embedding=model.token_embedding,
                    lm_head=model.lm_head,
                )

            if not mtp_logits:
                continue

        

            max_mtp = min(
                max(1, int(config.sample_max_mtp)),
                len(mtp_logits),
            )

            second_logits = mtp_logits[max_mtp - 1][:, -1, :]

            




            
            second = sample_token(
                second_logits,
                temperature=temperature,
                top_k=top_k,
            )
            idx = torch.cat((idx, second), dim=1)
            generated += 1

    finally:
        model.train(was_training)

    return idx[0].tolist()


@torch.no_grad()
def print_samples(
    model,
    tokenizer,
    train_data,
    val_data,
    train_cursor,
    val_cursor,
    config,
    device,
    amp_dtype,
    amp_enabled,
):
    was_training = model.training
    model.eval()

    prompt_len = max(1, int(config.seed_text_max_tokens))
    max_new = max(0, int(config.max_tokens))

    print("\n" + "=" * 88)
    print(
        f"SAMPLES | MTP heads={int(config.mtp_num_heads)} "
        f"| prompt tokens={prompt_len} | new tokens={max_new}"
    )
    print("=" * 88)

    try:
        for label, dataset, cursor, count in (
            ("TRAIN", train_data, train_cursor, int(config.train_samples)),
            ("VAL", val_data, val_cursor, int(config.val_samples)),
        ):
            for sample_index in range(max(0, count)):
                start = (
                    cursor + sample_index * max(1, prompt_len * 31)
                ) % dataset.length
                prompt = dataset.prompt(start, prompt_len)

                output = generate_sample(
                    model=model,
                    prompt_ids=prompt,
                    max_new_tokens=max_new,
                    config=config,
                    device=device,
                    amp_dtype=amp_dtype,
                    amp_enabled=amp_enabled,
                )

                prompt_text = tokenizer.decode(prompt, skip_special_tokens=True)
                generated_text = tokenizer.decode(
                    output[len(prompt):],
                    skip_special_tokens=True,
                )

                print(f"[{label} {sample_index + 1}]")
                print(f"  prompt:    {prompt_text!r}")
                print(f"  generated: {generated_text!r}")
    finally:
        model.train(was_training)

    print("=" * 88 + "\n", flush=True)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train the repository SLM.")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Override config.resume_from with a checkpoint path.",
    )
    args = parser.parse_args()

    config = ModelConfig()
    if args.resume is not None:
        config.resume_from = Path(args.resume)

    seed_everything(int(config.seed))

    device = get_device(config)
    amp_dtype, amp_enabled, scaler_enabled = get_amp_settings(
        config, device
    )

    if int(config.max_steps) <= 0:
        raise ValueError("max_steps must be positive.")
    if int(config.gradient_accumulation_steps) <= 0:
        raise ValueError("gradient_accumulation_steps must be positive.")
    if int(config.batch_size) <= 0:
        raise ValueError("batch_size must be positive.")
    if int(config.block_size) <= 0:
        raise ValueError("block_size must be positive.")
    if int(config.eval_iters) <= 0:
        raise ValueError("eval_iters must be positive.")

    train_data = SequentialTokenDataset(
        Path(config.train_path), config.block_size
    )
    val_data = SequentialTokenDataset(
        Path(config.val_path), config.block_size
    )

    tokenizer_path = Path(config.tokenizer_path)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    """
    if tokenizer.get_vocab_size(with_added_tokens=True) < int(config.vocab_size):
        raise ValueError(
            "Tokenizer vocabulary is smaller than config.vocab_size: "
            f"{tokenizer.get_vocab_size(with_added_tokens=True)} "
            f"< {config.vocab_size}"
        )
    """

     
    # Verify data IDs before training.
    train_max = int(np.max(train_data.data))
    val_max = int(np.max(val_data.data))
    if max(train_max, val_max) >= int(config.vocab_size):
        raise ValueError(
            f"Dataset contains token ID {max(train_max, val_max)}, "
            f"but vocab_size={config.vocab_size}."
        )

    model = build_model(config).to(device)
    parameter_count = model.parameter_count()
    trainable_count = model.parameter_count(trainable_only=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        betas=tuple(config.betas),
        eps=float(config.eps),
        weight_decay=float(config.weight_decay),
    )

    scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    # Compile only the training forward wrapper. Keep the original model
    # object for checkpointing, generation, and model helper methods.
    train_forward = model
    if bool(config.compile):
        if not hasattr(torch, "compile"):
            raise RuntimeError(
                "config.compile=True, but this PyTorch version has no torch.compile."
            )
        print("[COMPILE] Compiling model forward. First step may take longer.")
        train_forward = torch.compile(model)

    train_cursor = 0
    val_cursor = 0
    start_step = 0
    best_val = float("inf")

    if config.resume_from is not None:
        resume_path = Path(config.resume_from)
        (
            start_step,
            train_cursor,
            val_cursor,
            best_val,
            saved_config,
        ) = load_checkpoint(
            resume_path,
            model,
            optimizer,
            scaler,
            device,
        )
        print(
            f"[RESUME] {resume_path} | completed_step={start_step:,} "
            f"| train_cursor={train_cursor:,} | val_cursor={val_cursor:,}"
        )
        if saved_config:
            print(
                "[RESUME] Checkpoint configuration is present. "
                "Current config.py is used for runtime settings; model "
                "state loading verifies architecture compatibility."
            )

    if start_step >= int(config.max_steps):
        print(
            f"Checkpoint step {start_step} already reached max_steps="
            f"{config.max_steps}. Nothing to train."
        )
        return

    print("\n" + "=" * 96)
    print("SLM TRAINING")
    print("=" * 96)
    print(
        f"Model: {config.model_family} / {config.model_name} "
        f"| version={config.model_version}"
    )
    print(f"Description: {config.model_description}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(
            f"CUDA allocated: {torch.cuda.memory_allocated(device) / 2**30:.2f} GiB"
        )
    print(
        f"Precision: {config.dtype} | autocast={amp_enabled} "
        f"| GradScaler={scaler_enabled} | compile={config.compile}"
    )
    print(
        f"Parameters: {parameter_count:,} "
        f"({trainable_count:,} trainable)"
    )
    print(
        f"Layers={config.n_layer} | experts={config.num_experts} "
        f"| top_k={config.top_k} | MTP heads={config.mtp_num_heads}"
    )
    print(
        f"Train tokens={train_data.length:,} | Val tokens={val_data.length:,}"
    )
    print(
        f"Batch={config.batch_size} | accumulation="
        f"{config.gradient_accumulation_steps} | block={config.block_size} "
        f"| tokens/step="
        f"{config.batch_size * config.gradient_accumulation_steps * config.block_size:,}"
    )
    print(
        f"Steps={config.max_steps} | warmup={config.warmup_steps} "
        f"| eval every {config.eval_interval} ({config.eval_iters} batches) "
        f"| log every {config.log_interval} | save every {config.save_interval}"
    )
    print("=" * 96 + "\n", flush=True)

    # Initial evaluation and samples make a run inspectable before training.
    initial_val, val_cursor = evaluate(
        model,
        val_data,
        val_cursor,
        config,
        device,
        amp_dtype,
        amp_enabled,
    )
    print(
        "[INITIAL] "
        + format_losses("val", initial_val, int(config.mtp_num_heads)),
        flush=True,
    )
    print_samples(
        model,
        tokenizer,
        train_data,
        val_data,
        train_cursor,
        val_cursor,
        config,
        device,
        amp_dtype,
        amp_enabled,
    )

    interval_rows = []
    router_window = defaultdict(lambda: torch.zeros(
        int(config.num_experts), dtype=torch.float64
    ))
    interval_start = time.perf_counter()
    interval_train_seconds = 0.0
    total_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tokens_per_step = (
        int(config.batch_size)
        * int(config.gradient_accumulation_steps)
        * int(config.block_size)
    )

    for step in range(start_step, int(config.max_steps)):
        step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        micro_rows = []

        for _micro in range(int(config.gradient_accumulation_steps)):
            x, y, train_cursor = train_data.batch(
                config.batch_size,
                train_cursor,
                device,
            )

            with autocast_context(device, amp_dtype, amp_enabled):
                _, loss, details = train_forward(
                    x,
                    y,
                    return_loss_components=True,
                )
                scaled_loss = loss / int(config.gradient_accumulation_steps)

            scaler.scale(scaled_loss).backward()

            row = {
                "total": float(loss.detach().float().item()),
                "main": float(details["main"].detach().float().item()),
            }
            for i, value in enumerate(details["mtp"]):
                row[f"mtp{i + 1}"] = float(
                    value.detach().float().item()
                )
            micro_rows.append(row)

        lr = get_lr(step, config)
        for group in optimizer.param_groups:
            group["lr"] = lr

        scaler.unscale_(optimizer)
        if config.grad_clip is not None and float(config.grad_clip) > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(config.grad_clip),
            )
            grad_norm_value = float(grad_norm.detach().float().item())
        else:
            grad_norm_value = float("nan")

        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        new_scale = scaler.get_scale()

        # If GradScaler reduced its scale, the optimizer step was skipped
        # because of non-finite gradients. Do not update router bias then.
        optimizer_step_succeeded = (
            not scaler_enabled or new_scale >= old_scale
        )

        if optimizer_step_succeeded:
            collect_router_window(model, router_window)
            # Exactly once per optimizer update, after all microbatches.
            model.update_router_bias()

        interval_rows.extend(micro_rows)

        if device.type == "cuda":
            # CUDA launches are asynchronous; synchronize before timing so
            # step_time and tokens/sec reflect completed GPU work.
            torch.cuda.synchronize(device)

        step_time = time.perf_counter() - step_start
        interval_train_seconds += step_time
        tokens_per_second = tokens_per_step / max(step_time, 1e-9)

        if device.type == "cuda":
            allocated_gb = torch.cuda.memory_allocated(device) / 2**30
            reserved_gb = torch.cuda.memory_reserved(device) / 2**30
            peak_gb = torch.cuda.max_memory_allocated(device) / 2**30
        else:
            allocated_gb = reserved_gb = peak_gb = 0.0

        completed_step = step + 1

        # Periodic training log.
        if (
            completed_step % max(1, int(config.log_interval)) == 0
            or completed_step == int(config.max_steps)
        ):
            train_mean = mean_loss_dict(
                interval_rows, int(config.mtp_num_heads)
            )
            elapsed = time.perf_counter() - interval_start
            interval_tokens = (
                tokens_per_step
                * max(1, len(interval_rows))
                / int(config.gradient_accumulation_steps)
            )
            # Exclude evaluation and sample-generation wall time from the
            # training throughput figure.
            interval_tps = interval_tokens / max(
                interval_train_seconds, 1e-9
            )
            routing = router_summary(
                router_window, int(config.num_experts)
            )

            print(
                f"[TRAIN {completed_step:>7,}/{config.max_steps:,}] "
                f"{format_losses('train', train_mean, int(config.mtp_num_heads))} "
                f"| lr={lr:.3e} | grad={grad_norm_value:.3f} "
                f"| step={step_time:.2f}s | speed={tokens_per_second:,.0f} tok/s "
                f"| interval={interval_tps:,.0f} tok/s "
                f"| VRAM={allocated_gb:.2f}/{reserved_gb:.2f} GiB "
                f"(peak {peak_gb:.2f}) | {routing}",
                flush=True,
            )

            interval_rows.clear()
            router_window.clear()
            interval_start = time.perf_counter()
            interval_train_seconds = 0.0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

        # Evaluation and samples share the configured evaluation interval.
        do_eval = (
            int(config.eval_interval) > 0
            and completed_step % int(config.eval_interval) == 0
        )
        if do_eval:
            val_losses, val_cursor = evaluate(
                model,
                val_data,
                val_cursor,
                config,
                device,
                amp_dtype,
                amp_enabled,
            )

            print(
                f"[EVAL {completed_step:>7,}] "
                + format_losses(
                    "val",
                    val_losses,
                    int(config.mtp_num_heads),
                ),
                flush=True,
            )

            if val_losses["total"] < best_val:
                best_val = val_losses["total"]
                best_path = (
                    Path(config.checkpoint_dir)
                    / checkpoint_name(config, completed_step)
                )
                save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    scaler,
                    completed_step,
                    train_cursor,
                    val_cursor,
                    best_val,
                    config,
                )

            print_samples(
                model,
                tokenizer,
                train_data,
                val_data,
                train_cursor,
                val_cursor,
                config,
                device,
                amp_dtype,
                amp_enabled,
            )

        # Periodic full-state checkpoint.
        if (
            int(config.save_interval) > 0
            and completed_step % int(config.save_interval) == 0
        ):
            save_path = (
                Path(config.checkpoint_dir)
                / checkpoint_name(config, completed_step)
            )
            save_checkpoint(
                save_path,
                model,
                optimizer,
                scaler,
                completed_step,
                train_cursor,
                val_cursor,
                best_val,
                config,
            )

    # Always save the final state, even when max_steps is not divisible
    # by save_interval.
    final_step = int(config.max_steps)
    final_path = (
        Path(config.checkpoint_dir)
        / checkpoint_name(config, final_step)
    )
    save_checkpoint(
        final_path,
        model,
        optimizer,
        scaler,
        final_step,
        train_cursor,
        val_cursor,
        best_val,
        config,
    )

    elapsed = time.perf_counter() - total_start
    print("\n" + "=" * 96)
    print("TRAINING FINISHED")
    print("=" * 96)
    print(f"Completed optimizer steps: {final_step:,}")
    print(f"Elapsed: {elapsed / 3600:.2f} hours")
    print(f"Final checkpoint: {final_path}")
    print(f"Best validation loss: {best_val:.6f}")
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
