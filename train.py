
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

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from config import ModelConfig
from model import build_model


# ============================================================
# UTILITIES
# ============================================================

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp(config, device):
    names = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    name = str(config.dtype).lower()
    if name not in names:
        raise ValueError(f"Unsupported dtype: {config.dtype}")

    dtype = names[name]
    enabled = (
        device.type == "cuda" and dtype != torch.float32
    ) or (
        device.type == "cpu" and dtype == torch.bfloat16
    )
    scaler_enabled = device.type == "cuda" and dtype == torch.float16
    return dtype, enabled, scaler_enabled


def autocast(device, dtype, enabled):
    return torch.autocast(
        device_type=device.type,
        dtype=dtype,
        enabled=enabled,
    )


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_lr(step, config):
    peak = float(config.learning_rate)
    floor = float(config.min_lr)

    if config.warmup_steps > 0 and step < config.warmup_steps:
        return peak * (step + 1) / config.warmup_steps

    duration = max(1, config.max_steps - config.warmup_steps)
    progress = min(
        1.0,
        max(0, step - config.warmup_steps) / duration,
    )
    coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor + coefficient * (peak - floor)


def safe_name(value):
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value))
    return value.strip("._") or "model"


def config_dict(config):
    result = asdict(config)
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in result.items()
    }


# ============================================================
# SEQUENTIAL UINT16 DATASET
# ============================================================

class SequentialTokenDataset:
    def __init__(self, path, block_size):
        self.path = Path(path)

        if not self.path.is_file():
            raise FileNotFoundError(f"Dataset not found: {self.path}")
        if self.path.stat().st_size % 2:
            raise ValueError(f"Invalid uint16 dataset: {self.path}")

        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.length = int(self.data.size)
        self.block_size = int(block_size)
        self.stride = self.block_size + 1
        self.last_start = self.length - self.stride

        if self.last_start <= 0:
            raise ValueError(f"Dataset too small: {self.length} tokens")

    def batch(self, batch_size, cursor, device):
        cursor = int(cursor) % (self.last_start + 1)

        starts = (
            cursor
            + np.arange(int(batch_size), dtype=np.int64) * self.stride
        ) % (self.last_start + 1)

        offsets = np.arange(self.stride, dtype=np.int64)
        positions = (starts[:, None] + offsets[None, :]) % self.length

        tokens = np.asarray(self.data[positions], dtype=np.int64)
        tokens = torch.from_numpy(tokens)

        x = tokens[:, :-1].contiguous().to(device=device, dtype=torch.long)
        y = tokens[:, 1:].contiguous().to(device=device, dtype=torch.long)

        next_cursor = (
            cursor + int(batch_size) * self.stride
        ) % (self.last_start + 1)

        return x, y, int(next_cursor)

    def prompt(self, start, length):
        length = max(1, min(int(length), self.length - 1))
        positions = (
            int(start) + np.arange(length, dtype=np.int64)
        ) % self.length
        return np.asarray(self.data[positions], dtype=np.int64).tolist()


# ============================================================
# LOSS REPORTING
# ============================================================

def mean_losses(rows, mtp_heads):
    if not rows:
        return {"total": float("nan"), "main": float("nan"), "mtp": []}

    result = {
        "total": np.mean([row["total"] for row in rows]),
        "main": np.mean([row["main"] for row in rows]),
        "mtp": [],
    }

    for head in range(mtp_heads):
        key = f"mtp{head + 1}"
        result["mtp"].append(np.mean([row[key] for row in rows]))

    return result


def loss_row(loss, details):
    row = {
        "total": float(loss.detach().float().item()),
        "main": float(details["main"].detach().float().item()),
    }
    for i, value in enumerate(details["mtp"]):
        row[f"mtp{i + 1}"] = float(value.detach().float().item())
    return row


def format_losses(prefix, losses, mtp_heads):
    result = (
        f"{prefix} total={losses['total']:.4f} "
        f"main={losses['main']:.4f}"
    )
    for i in range(mtp_heads):
        result += f" mtp{i + 1}={losses['mtp'][i]:.4f}"
    return result


@torch.no_grad()
def evaluate(model, dataset, cursor, config, device, amp_dtype, amp_enabled):
    was_training = model.training
    model.eval()
    rows = []

    try:
        for _ in range(int(config.eval_iters)):
            x, y, cursor = dataset.batch(
                config.batch_size, cursor, device
            )

            with autocast(device, amp_dtype, amp_enabled):
                _, loss, details = model(
                    x, y, return_loss_components=True
                )

            rows.append(loss_row(loss, details))
    finally:
        model.train(was_training)

    return mean_losses(rows, int(config.mtp_num_heads)), cursor


# ============================================================
# MOE ROUTING
# ============================================================

def collect_router_stats(model, window):
    for name, counts in model.get_router_stats().items():
        counts = counts.detach().double().cpu()
        if name not in window:
            window[name] = counts.clone()
        else:
            window[name] += counts


def router_summary(window, num_experts):
    if not window:
        return "MoE=n/a"

    cvs, peaks, active = [], [], []

    for counts in window.values():
        total = counts.sum().item()
        if total <= 0:
            continue

        mean = total / num_experts
        cv = (torch.mean((counts - mean) ** 2).sqrt() / mean).item()

        cvs.append(cv)
        peaks.append((counts.max() / total).item())
        active.append((counts > 0).sum().item() / num_experts)

    if not cvs:
        return "MoE=no assignments"

    avg_cv = sum(cvs) / len(cvs)
    worst_cv = max(cvs)
    label = (
        "balanced" if worst_cv < 0.25
        else "moderate-skew" if worst_cv < 0.75
        else "uneven"
    )

    return (
        f"MoE={label} CV(avg/worst)={avg_cv:.2f}/{worst_cv:.2f} "
        f"peak={100 * max(peaks):.1f}% "
        f"active={100 * sum(active) / len(active):.0f}%"
    )


# ============================================================
# CHECKPOINTS
# ============================================================

def checkpoint_name(config, step):
    return (
        f"{safe_name(config.model_family)}_"
        f"{safe_name(config.model_name)}_{step:07d}.pt"
    )


def get_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    if not state:
        return

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])

    # CPU RNG state must remain a CPU ByteTensor.
    torch.set_rng_state(state["torch"].cpu())

    # CUDA RNG states must also be supplied as CPU ByteTensors.
    if torch.cuda.is_available() and "cuda" in state:
        cuda_states = [rng_state.cpu() for rng_state in state["cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)




def save_checkpoint(
    path, model, optimizer, scaler, step,
    train_cursor, val_cursor, best_val, config,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "format_version": 1,
        "step": int(step),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "train_cursor": int(train_cursor),
        "val_cursor": int(val_cursor),
        "best_val_loss": float(best_val),
        "config": config_dict(config),
        "rng": get_rng_state(),
    }

    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)
    print(f"[SAVE] {path} | step={step:,}", flush=True)


def load_checkpoint(path, model, optimizer, scaler, device):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        state = torch.load(
            path, map_location=device, weights_only=False
        )
    except TypeError:
        state = torch.load(path, map_location=device)

    required = {
        "step", "model", "optimizer", "train_cursor",
        "val_cursor", "config", "rng",
    }
    missing = required - state.keys()
    if missing:
        raise RuntimeError(f"Incomplete checkpoint: {sorted(missing)}")

    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])

    if "scaler" in state:
        scaler.load_state_dict(state["scaler"])

    restore_rng(state["rng"])

    return (
        int(state["step"]),
        int(state["train_cursor"]),
        int(state["val_cursor"]),
        float(state.get("best_val_loss", float("inf"))),
    )


# ============================================================
# GENERATION
# ============================================================

def sample_token(logits, temperature=0.8, top_k=40):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    logits = logits.float() / temperature

    if top_k is not None and int(top_k) > 0:
        k = min(int(top_k), logits.size(-1))
        threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


@torch.no_grad()
def generate_sample(
    model, prompt_ids, max_new_tokens, config,
    device, amp_dtype, amp_enabled,
    temperature=0.8, top_k=40,
):
    """
    One generation cycle:
      1. Main model predicts token A.
      2. Main model recomputes hidden states for context + A.
      3. MTP1 predicts token B.

    Forward counters count actual model/block invocations.
    """

    was_training = model.training
    model.eval()

    idx = torch.tensor(
        [prompt_ids], dtype=torch.long, device=device
    )

    mtp_enabled = model.mtp is not None and int(config.mtp_num_heads) == 1

    stats = {
        "main_forward": 0,
        "mtp_forward": 0,
        "main_tokens": 0,
        "mtp_tokens": 0,
        "generated_tokens": 0,
        "seconds": 0.0,
        "tokens_per_second": 0.0,
    }

    synchronize(device)
    start = time.perf_counter()
    generated = 0

    try:
        while generated < int(max_new_tokens):
            context = idx[:, -int(config.block_size):]

            # Main model predicts the first token.
            with autocast(device, amp_dtype, amp_enabled):
                logits, _ = model(context)

            stats["main_forward"] += 1

            first = sample_token(logits[:, -1, :], temperature, top_k)
            idx = torch.cat((idx, first), dim=1)
            generated += 1
            stats["main_tokens"] += 1

            if not mtp_enabled or generated >= int(max_new_tokens):
                continue

            # Recompute main hidden states after adding the first token.
            extended = torch.cat((context, first), dim=1)
            extended = extended[:, -int(config.block_size):]

            with autocast(device, amp_dtype, amp_enabled):
                hidden = model.token_embedding(extended)
                for block in model.blocks:
                    hidden = block(hidden)
                hidden = model.final_norm(hidden)

            stats["main_forward"] += 1

            # Dummy is a shape placeholder, not an input embedding.
            dummy = torch.zeros(
                (extended.size(0), 1),
                dtype=torch.long,
                device=device,
            )
            mtp_tokens = torch.cat((extended, dummy), dim=1)

            # MTP1 predicts the token after the main prediction.
            with autocast(device, amp_dtype, amp_enabled):
                mtp_logits = model.mtp(
                    tokens=mtp_tokens,
                    main_hidden=hidden,
                    embedding=model.token_embedding,
                    lm_head=model.lm_head,
                )

            stats["mtp_forward"] += 1

            second = sample_token(
                mtp_logits[:, -1, :],
                temperature,
                top_k,
            )

            idx = torch.cat((idx, second), dim=1)
            generated += 1
            stats["mtp_tokens"] += 1

    finally:
        synchronize(device)
        stats["seconds"] = time.perf_counter() - start
        stats["generated_tokens"] = generated
        stats["tokens_per_second"] = generated / max(stats["seconds"], 1e-9)
        model.train(was_training)

    stats["total_forward"] = (
        stats["main_forward"] + stats["mtp_forward"]
    )
    stats["forward_per_token"] = (
        stats["total_forward"] / max(generated, 1)
    )

    return idx[0].tolist(), stats


@torch.no_grad()
def print_samples(
    model, tokenizer, train_data, val_data,
    train_cursor, val_cursor, config,
    device, amp_dtype, amp_enabled,
):
    prompt_len = max(1, int(config.seed_text_max_tokens))
    max_new = max(0, int(config.max_tokens))

    print("\n" + "=" * 96)
    print(
        f"SAMPLES | MTP enabled={model.mtp is not None} "
        f"| heads={config.mtp_num_heads} "
        f"| prompt={prompt_len} | max_new={max_new}"
    )
    print("=" * 96)

    # Do not let sample generation consume the training RNG stream.
    saved_rng = get_rng_state()
    was_training = model.training

    try:
        for label, dataset, cursor, count in (
            ("TRAIN", train_data, train_cursor, int(config.train_samples)),
            ("VAL", val_data, val_cursor, int(config.val_samples)),
        ):
            for i in range(max(0, count)):
                start = (
                    cursor + i * max(1, prompt_len * 31)
                ) % dataset.length

                prompt = dataset.prompt(start, prompt_len)

                output, stats = generate_sample(
                    model, prompt, max_new, config,
                    device, amp_dtype, amp_enabled,
                )

                prompt_text = tokenizer.decode(
                    prompt, skip_special_tokens=True
                )
                generated_text = tokenizer.decode(
                    output[len(prompt):], skip_special_tokens=True
                )

                print(f"[{label} {i + 1}]")
                print(f"  prompt:    {prompt_text!r}")
                print(f"  generated: {generated_text!r}")
                print(
                    f"  generation={stats['seconds']:.3f}s "
                    f"| speed={stats['tokens_per_second']:,.1f} tok/s"
                )
                print(
                    f"  tokens={stats['generated_tokens']} "
                    f"| main_tokens={stats['main_tokens']} "
                    f"| MTP1_tokens={stats['mtp_tokens']}"
                )
                print(
                    f"  forward: main={stats['main_forward']} "
                    f"| MTP={stats['mtp_forward']} "
                    f"| total={stats['total_forward']} "
                    f"| forward/token={stats['forward_per_token']:.2f}"
                )

                if stats["mtp_tokens"] == 0:
                    print("  MTP STATUS: not used")
                else:
                    print(
                        f"  MTP STATUS: used for "
                        f"{stats['mtp_tokens']} token(s)"
                    )

                print()

    finally:
        restore_rng(saved_rng)
        model.train(was_training)

    print("=" * 96 + "\n", flush=True)


# ============================================================
# TRAINING
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    config = ModelConfig()
    if args.resume:
        config.resume_from = Path(args.resume)

    seed_everything(int(config.seed))

    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    amp_dtype, amp_enabled, scaler_enabled = get_amp(config, device)

    if config.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if config.batch_size <= 0 or config.gradient_accumulation_steps <= 0:
        raise ValueError("Batch size and accumulation must be positive")
    if config.eval_iters <= 0:
        raise ValueError("eval_iters must be positive")

    train_data = SequentialTokenDataset(config.train_path, config.block_size)
    val_data = SequentialTokenDataset(config.val_path, config.block_size)

    tokenizer = Tokenizer.from_file(str(config.tokenizer_path))

    for name, dataset in (("train", train_data), ("val", val_data)):
        maximum = int(np.max(dataset.data))
        if maximum >= config.vocab_size:
            raise ValueError(
                f"{name} dataset ID {maximum} exceeds vocab_size={config.vocab_size}"
            )

    model = build_model(config).to(device)
    parameters = model.parameter_count()
    trainable = model.parameter_count(trainable_only=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        betas=tuple(config.betas),
        eps=float(config.eps),
        weight_decay=float(config.weight_decay),
    )

    scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    train_forward = model

    if config.compile:
        if config.use_tensorized_engram and config.engram_cpu_offload:
            print(
                "[COMPILE] Disabled because CPU-offloaded "
                "Tensorized Engram uses CPU/GPU transfers."
            )
        else:
            if not hasattr(torch, "compile"):
                raise RuntimeError("torch.compile is unavailable")

            print("[COMPILE] Compiling training forward; first step may be slower")
            train_forward = torch.compile(model)

    
    start_step = 0
    train_cursor = 0
    val_cursor = 0
    best_val = float("inf")

    if config.resume_from is not None:
        (
            start_step, train_cursor, val_cursor, best_val
        ) = load_checkpoint(
            config.resume_from, model, optimizer, scaler, device
        )
        print(
            f"[RESUME] {config.resume_from} "
            f"| step={start_step:,} "
            f"| train_cursor={train_cursor:,} "
            f"| val_cursor={val_cursor:,}"
        )

    if start_step >= config.max_steps:
        print("Checkpoint has already reached max_steps.")
        return

    tokens_per_step = (
        int(config.batch_size)
        * int(config.gradient_accumulation_steps)
        * int(config.block_size)
    )

    print("\n" + "=" * 96)
    print("SLM TRAINING")
    print("=" * 96)
    print(f"Model: {config.model_family} / {config.model_name}")
    print(f"Version: {config.model_version}")
    print(f"Description: {config.model_description}")
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    print(
        f"Precision={config.dtype} | autocast={amp_enabled} "
        f"| GradScaler={scaler_enabled} | compile={config.compile}"
    )
    print(f"Parameters: {parameters:,} ({trainable:,} trainable)")
    print(
        f"Layers={config.n_layer} | experts={config.num_experts} "
        f"| top_k={config.top_k} | MTP heads={config.mtp_num_heads}"
    )
    print(
        f"Train tokens={train_data.length:,} "
        f"| Val tokens={val_data.length:,}"
    )
    print(
        f"Batch={config.batch_size} | accumulation="
        f"{config.gradient_accumulation_steps} | block={config.block_size} "
        f"| tokens/step={tokens_per_step:,}"
    )
    print(
        f"Steps={config.max_steps} | warmup={config.warmup_steps} "
        f"| eval every {config.eval_interval} "
        f"| log every {config.log_interval} "
        f"| save every {config.save_interval}"
    )
    print("=" * 96 + "\n", flush=True)

    initial_val, val_cursor = evaluate(
        model, val_data, val_cursor, config,
        device, amp_dtype, amp_enabled,
    )
    print(
        "[INITIAL] "
        + format_losses("val", initial_val, config.mtp_num_heads),
        flush=True,
    )

    print_samples(
        model, tokenizer, train_data, val_data,
        train_cursor, val_cursor, config,
        device, amp_dtype, amp_enabled,
    )

    interval_rows = []
    router_window = defaultdict(
        lambda: torch.zeros(config.num_experts, dtype=torch.float64)
    )
    interval_start = time.perf_counter()
    interval_train_seconds = 0.0
    total_start = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(start_step, int(config.max_steps)):
        step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        micro_rows = []

        for _ in range(int(config.gradient_accumulation_steps)):
            x, y, train_cursor = train_data.batch(
                config.batch_size, train_cursor, device
            )

            with autocast(device, amp_dtype, amp_enabled):
                _, loss, details = train_forward(
                    x, y, return_loss_components=True
                )
                scaled_loss = loss / config.gradient_accumulation_steps

            scaler.scale(scaled_loss).backward()
            micro_rows.append(loss_row(loss, details))

        lr = get_lr(step, config)
        for group in optimizer.param_groups:
            group["lr"] = lr

        scaler.unscale_(optimizer)

        if config.grad_clip is not None and config.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config.grad_clip)
            )
            grad_value = float(grad_norm.detach().float().item())
        else:
            grad_value = float("nan")

        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        new_scale = scaler.get_scale()

        update_succeeded = not scaler_enabled or new_scale >= old_scale

        if update_succeeded:
            collect_router_stats(model, router_window)
            model.update_router_bias()

        interval_rows.extend(micro_rows)

        synchronize(device)
        step_time = time.perf_counter() - step_start
        interval_train_seconds += step_time
        step_tps = tokens_per_step / max(step_time, 1e-9)

        if device.type == "cuda":
            allocated = torch.cuda.memory_allocated(device) / 2**30
            reserved = torch.cuda.memory_reserved(device) / 2**30
            peak = torch.cuda.max_memory_allocated(device) / 2**30
        else:
            allocated = reserved = peak = 0.0

        completed = step + 1

        if (
            completed % max(1, int(config.log_interval)) == 0
            or completed == config.max_steps
        ):
            train_mean = mean_losses(interval_rows, config.mtp_num_heads)

            interval_tokens = (
                tokens_per_step
                * len(interval_rows)
                / config.gradient_accumulation_steps
            )
            interval_tps = interval_tokens / max(interval_train_seconds, 1e-9)

            routing = router_summary(router_window, config.num_experts)

            print(
                f"[TRAIN {completed:>7,}/{config.max_steps:,}] "
                f"{format_losses('train', train_mean, config.mtp_num_heads)} "
                f"| lr={lr:.3e} | grad={grad_value:.3f} "
                f"| step={step_time:.2f}s "
                f"| speed={step_tps:,.0f} tok/s "
                f"| interval={interval_tps:,.0f} tok/s "
                f"| VRAM={allocated:.2f}/{reserved:.2f} GiB "
                f"(peak {peak:.2f}) | {routing}",
                flush=True,
            )

            interval_rows.clear()
            router_window.clear()
            interval_start = time.perf_counter()
            interval_train_seconds = 0.0

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

        # ----------------------------------------------------
        # EVALUATION
        # ----------------------------------------------------

        do_eval = (
            config.eval_interval > 0
            and completed % config.eval_interval == 0
        )

        if do_eval:
            val_losses, val_cursor = evaluate(
                model, val_data, val_cursor, config,
                device, amp_dtype, amp_enabled,
            )

            print(
                f"[EVAL {completed:>7,}] "
                + format_losses("val", val_losses, config.mtp_num_heads),
                flush=True,
            )

            if val_losses["total"] < best_val:
                best_val = val_losses["total"]
                best_path = (
                    Path(config.checkpoint_dir)
                    / checkpoint_name(config, completed)
                )
                save_checkpoint(
                    best_path, model, optimizer, scaler, completed,
                    train_cursor, val_cursor, best_val, config,
                )

            print_samples(
                model, tokenizer, train_data, val_data,
                train_cursor, val_cursor, config,
                device, amp_dtype, amp_enabled,
            )

        # ----------------------------------------------------
        # PERIODIC CHECKPOINT
        # ----------------------------------------------------

        if (
            config.save_interval > 0
            and completed % config.save_interval == 0
        ):
            save_path = (
                Path(config.checkpoint_dir)
                / checkpoint_name(config, completed)
            )
            save_checkpoint(
                save_path, model, optimizer, scaler, completed,
                train_cursor, val_cursor, best_val, config,
            )

    # Always save the final state.
    final_path = (
        Path(config.checkpoint_dir)
        / checkpoint_name(config, config.max_steps)
    )
    save_checkpoint(
        final_path, model, optimizer, scaler, config.max_steps,
        train_cursor, val_cursor, best_val, config,
    )

    elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 96)
    print("TRAINING FINISHED")
    print("=" * 96)
    print(f"Completed optimizer steps: {config.max_steps:,}")
    print(f"Elapsed: {elapsed / 3600:.2f} hours")
    print(f"Final checkpoint: {final_path}")
    print(f"Best validation loss: {best_val:.6f}")
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
