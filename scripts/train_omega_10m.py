#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Phase 1 OMEGA-10M Training Script (T4 x2 DDP FP16 + AdamW + WSD).
Supports single-GPU or `torchrun --nproc_per_node=2`, reads packed uint16 shards
(`--train-bin`), asserts exact parameter count against configs/models/omega-10m.json,
saves periodic checkpoints + SHA256SUMS, and syncs to an existing rclone remote
(default: gdrive_models:) without ever recreating remotes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np


def normalize_remote_prefix(remote: str) -> str:
    """Return canonical '<remote>:' prefix."""
    base = remote.split(":", 1)[0].strip() if ":" in remote else remote.strip()
    if not base:
        raise ValueError("rclone remote name cannot be empty")
    return f"{base}:"


def sync_to_gdrive(
    local_dir: Path,
    remote_target: str = "gdrive_models:omega-foundation/checkpoints/omega-10m",
) -> None:
    """Check configured remote prefix in `rclone listremotes` and sync without recreating remotes."""
    remote_prefix = normalize_remote_prefix(remote_target)
    listed = subprocess.run(
        ["rclone", "listremotes"],
        check=True,
        capture_output=True,
        text=True,
    )
    remotes = {line.strip() for line in listed.stdout.splitlines() if line.strip()}
    if remote_prefix not in remotes:
        raise RuntimeError(
            f"Configured rclone remote '{remote_prefix}' not found in `rclone listremotes` "
            f"({sorted(remotes)}). Refusing to create or modify rclone remotes."
        )

    dest = remote_target if ":" in remote_target else f"{remote_prefix}{remote_target}"
    subprocess.run(
        [
            "rclone",
            "copy",
            str(local_dir),
            dest,
            "--transfers",
            "4",
            "--checksum",
            "--retries",
            "5",
            "--low-level-retries",
            "10",
        ],
        check=True,
    )


def write_sha256sums(directory: Path) -> Path:
    """Write SHA256SUMS for all regular files in directory."""
    sums_path = directory / "SHA256SUMS"
    lines: list[str] = []
    for fp in sorted(directory.iterdir()):
        if fp.is_file() and fp.name != "SHA256SUMS":
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()
            lines.append(f"{digest}  {fp.name}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def wsd_lr_multiplier(step: int, total_steps: int, warmup_ratio: float, cooldown_ratio: float) -> float:
    """Warmup-Stable-Decay learning-rate schedule multiplier in [0.0, 1.0]."""
    warmup_steps = max(int(total_steps * warmup_ratio), 1)
    cooldown_steps = max(int(total_steps * cooldown_ratio), 1)
    decay_start = max(total_steps - cooldown_steps, warmup_steps)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if step >= decay_start:
        progress = min((step - decay_start) / max(cooldown_steps, 1), 1.0)
        return max(0.0, 1.0 - progress)
    return 1.0


def build_omega_model(cfg: dict):
    """Construct OmegaForCausalLM matching configs/models/*.json parameter math."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm = x.pow(2).mean(dim=-1, keepdim=True)
            return x * torch.rsqrt(norm + self.eps) * self.weight

    def apply_rope(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def rotate_half(t: torch.Tensor) -> torch.Tensor:
            half = t.shape[-1] // 2
            return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

        return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

    class OmegaBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d = cfg["d_model"]
            nh = cfg["n_heads"]
            nkv = cfg["n_kv_heads"]
            hd = d // nh
            dff = cfg["d_ff"]
            eps = cfg["norm"]["eps"]

            self.input_layernorm = RMSNorm(d, eps)
            self.q_proj = nn.Linear(d, nh * hd, bias=False)
            self.k_proj = nn.Linear(d, nkv * hd, bias=False)
            self.v_proj = nn.Linear(d, nkv * hd, bias=False)
            self.o_proj = nn.Linear(nh * hd, d, bias=False)
            self.q_norm = RMSNorm(hd, eps)
            self.k_norm = RMSNorm(hd, eps)

            self.post_attention_layernorm = RMSNorm(d, eps)
            self.gate_proj = nn.Linear(d, dff, bias=False)
            self.up_proj = nn.Linear(d, dff, bias=False)
            self.down_proj = nn.Linear(dff, d, bias=False)
            self.nh = nh
            self.nkv = nkv
            self.hd = hd

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            h = self.input_layernorm(x)
            q = self.q_norm(self.q_proj(h).view(b, s, self.nh, self.hd)).transpose(1, 2)
            k = self.k_norm(self.k_proj(h).view(b, s, self.nkv, self.hd)).transpose(1, 2)
            v = self.v_proj(h).view(b, s, self.nkv, self.hd).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            if self.nkv != self.nh:
                rep = self.nh // self.nkv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(b, s, d))
            m = self.post_attention_layernorm(x)
            x = x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))
            return x

    class OmegaForCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d = cfg["d_model"]
            hd = d // cfg["n_heads"]
            self.embed_tokens = nn.Embedding(cfg["vocab_size"], d)
            self.layers = nn.ModuleList([OmegaBlock() for _ in range(cfg["n_layers"])])
            self.norm = RMSNorm(d, cfg["norm"]["eps"])
            self.lm_head = None if cfg["tie_word_embeddings"] else nn.Linear(d, cfg["vocab_size"], bias=False)
            inv_freq = 1.0 / (
                float(cfg["attention"]["rope_theta"])
                ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)

            res_std = 0.02 / math.sqrt(2 * cfg["n_layers"])
            for name, p in self.named_parameters():
                if name.endswith("weight") and p.ndim == 2:
                    std = res_std if ("o_proj" in name or "down_proj" in name) else 0.02
                    nn.init.normal_(p, mean=0.0, std=std)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            seq_len = input_ids.shape[1]
            t = torch.arange(seq_len, device=input_ids.device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()[None, None, :, :]
            sin = emb.sin()[None, None, :, :]

            h = self.embed_tokens(input_ids)
            cos_h = cos.to(dtype=h.dtype)
            sin_h = sin.to(dtype=h.dtype)
            for layer in self.layers:
                h = layer(h, cos_h, sin_h)
            h = self.norm(h)
            if self.lm_head is None:
                return F.linear(h, self.embed_tokens.weight)
            return self.lm_head(h)

    model = OmegaForCausalLM()
    actual = sum(p.numel() for p in model.parameters())
    expected = int(cfg["verified_total_params"])
    if actual != expected:
        raise AssertionError(f"Parameter count mismatch: actual={actual:,} != expected={expected:,}")
    return model


def to_cpu_tree(obj):
    """Recursively detach and copy tensors in nested structures to CPU."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu_tree(v) for v in obj)
    return obj


def assert_global_batch_tokens(
    micro_bs: int,
    grad_accum: int,
    world_size: int,
    seq_len: int,
    expected: int = 131_072,
    allow_custom: bool = False,
) -> int:
    """Validate exact global tokens per optimizer step unless explicitly overridden."""
    global_tokens = int(micro_bs) * int(grad_accum) * int(world_size) * int(seq_len)
    if not allow_custom and global_tokens != expected:
        raise AssertionError(
            f"Global batch size mismatch: {micro_bs} * {grad_accum} * {world_size} * {seq_len} "
            f"= {global_tokens:,} != expected {expected:,} (pass --allow-custom-batch to override)"
        )
    return global_tokens


def capture_rng_states(np_rng: np.random.Generator, val_rng: np.random.Generator) -> dict:
    """Capture NumPy, PyTorch, and Python RNG states for deterministic checkpoint resume."""
    import torch

    return {
        "np_rng": np_rng.bit_generator.state,
        "val_rng": val_rng.bit_generator.state,
        "torch": torch.get_rng_state().cpu(),
        "python_random": random.getstate(),
    }


def restore_rng_states(rng_states: dict, rank: int = 0) -> tuple[np.random.Generator, np.random.Generator]:
    """Restore Python, PyTorch, and rank-aware NumPy RNG states from checkpoint payload."""
    import torch

    if "python_random" in rng_states:
        random.setstate(rng_states["python_random"])
    if "torch" in rng_states:
        torch_state = rng_states["torch"]
        torch.set_rng_state(torch_state.cpu() if hasattr(torch_state, "cpu") else torch_state)

    def _restore_np(key: str, fallback_seed: int) -> np.random.Generator:
        if key in rng_states:
            bg = np.random.PCG64()
            bg.state = rng_states[key]
            if rank > 0:
                bg = bg.jumped(rank)
            return np.random.Generator(bg)
        return np.random.default_rng(fallback_seed + rank)

    return _restore_np("np_rng", 42), _restore_np("val_rng", 1042)


def sample_batch(
    memmap_arr: np.memmap | None,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device,
    rank: int = 0,
    world_size: int = 1,
):
    """Sample (x, y) batch from disjoint per-rank uint16 memmap slices or synthetic fallback."""
    import torch

    if memmap_arr is None:
        tok = torch.randint(0, vocab_size, (batch_size, seq_len + 1), device=device)
        return tok[:, :-1], tok[:, 1:]

    max_start = len(memmap_arr) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"train.bin too small ({len(memmap_arr)} tokens) for seq_len={seq_len}")
    ws = max(int(world_size), 1)
    if ws > 1:
        span = max_start // ws
        if span <= 0:
            raise ValueError(
                f"Shard too small ({len(memmap_arr)} tokens) to partition [0, {max_start}) across world_size={ws}"
            )
        rank_lo = int(rank) * span
        rank_hi = (int(rank) + 1) * span if int(rank) < ws - 1 else max_start
    else:
        rank_lo = 0
        rank_hi = max_start
    starts = rng.integers(rank_lo, rank_hi, size=batch_size)
    batch = np.stack([memmap_arr[s : s + seq_len + 1].astype(np.int64) for s in starts])
    tok = torch.from_numpy(batch).to(device, non_blocking=True)
    return tok[:, :-1], tok[:, 1:]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train OMEGA-10M baseline")
    parser.add_argument("--train-config", type=Path, default=Path("configs/training/t4_ddp_10m.yaml"))
    parser.add_argument("--config", type=Path, default=None, help="Override model config JSON path")
    parser.add_argument("--train-bin", type=Path, default=None, help="Path to uint16 train.bin shard")
    parser.add_argument("--val-bin", type=Path, default=None, help="Path to uint16 val.bin shard")
    parser.add_argument("--out-dir", type=Path, default=None, help="Override checkpoint output dir")
    parser.add_argument(
        "--rclone-remote",
        default=os.environ.get("OMEGA_RCLONE_REMOTE", ""),
        help="Override rclone remote target or prefix (defaults to YAML or gdrive_models:)",
    )
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size override")
    parser.add_argument("--grad-accum", type=int, default=None, help="Grad accumulation override")
    parser.add_argument("--save-every", type=int, default=100, help="Checkpoint interval in steps")
    parser.add_argument("--eval-every", type=int, default=100, help="Validation eval interval in steps")
    parser.add_argument("--eval-batches", type=int, default=10, help="Batches per validation eval")
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import yaml

    tcfg = yaml.safe_load(args.train_config.read_text(encoding="utf-8"))
    model_cfg_path = args.config or Path(tcfg["model_config"])
    mcfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))
    ckpt_cfg = tcfg.get("checkpoint", {})
    remote_target = args.rclone_remote.strip() or ckpt_cfg.get(
        "rclone_remote", "gdrive_models:omega-foundation/checkpoints/omega-10m"
    )
    if ":" not in remote_target:
        remote_target = f"{normalize_remote_prefix(remote_target)}omega-foundation/checkpoints/omega-10m"

    if args.dry_run:
        print(
            json.dumps(
                {
                    "model": mcfg["name"],
                    "verified_total_params": mcfg["verified_total_params"],
                    "rclone_remote": remote_target,
                    "remote_prefix": normalize_remote_prefix(remote_target),
                },
                indent=2,
            )
        )
        return 0

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda" and tcfg.get("precision") == "fp16_grad_scaler"
    raw_model = build_omega_model(mcfg).to(device)
    model = DDP(raw_model, device_ids=[local_rank]) if (is_ddp and device.type == "cuda") else raw_model

    opt_cfg = tcfg["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(opt_cfg["lr"]),
        betas=tuple(opt_cfg["betas"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    batch_cfg = tcfg["batch"]
    micro_bs = int(args.batch_size or batch_cfg["micro_batch_size"])
    grad_accum = int(args.grad_accum or batch_cfg["grad_accum_steps"])
    seq_len = int(batch_cfg["seq_len"])
    sched_cfg = tcfg["schedule"]
    hard_stop_sec = float(ckpt_cfg.get("hard_stop_minutes", 675)) * 60.0
    local_dir = args.out_dir or Path(ckpt_cfg.get("local_dir", "/kaggle/working/ckpt_latest"))
    if rank == 0:
        local_dir.mkdir(parents=True, exist_ok=True)

    if args.train_bin is not None and not args.train_bin.is_file():
        raise FileNotFoundError(f"Missing --train-bin shard: {args.train_bin}")
    if args.val_bin is not None and not args.val_bin.is_file():
        raise FileNotFoundError(f"Missing --val-bin shard: {args.val_bin}")

    train_arr = np.memmap(args.train_bin, dtype=np.uint16, mode="r") if args.train_bin is not None else None
    val_arr = np.memmap(args.val_bin, dtype=np.uint16, mode="r") if args.val_bin is not None else None
    rng = np.random.default_rng(42 + rank)
    val_rng = np.random.default_rng(1042 + rank)
    metrics_path = local_dir / "metrics.jsonl"

    def log_metric(record: dict) -> None:
        if rank != 0:
            return
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(record) + "\n")

    def evaluate_val(step_idx: int) -> None:
        if val_arr is None or rank != 0:
            return
        raw_model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for _ in range(args.eval_batches):
                vx, vy = sample_batch(val_arr, mcfg["vocab_size"], micro_bs, seq_len, val_rng, device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    vlogits = raw_model(vx)
                    vloss = F.cross_entropy(vlogits.reshape(-1, vlogits.size(-1)), vy.reshape(-1))
                losses.append(float(vloss.item()))
        raw_model.train()
        val_loss = sum(losses) / max(len(losses), 1)
        val_ppl = math.exp(min(val_loss, 20.0))
        print(f"step={step_idx}/{args.max_steps} val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}")
        log_metric({"step": step_idx, "val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2)})

    def save_checkpoint(step_idx: int) -> None:
        if rank != 0:
            return
        step_dir = local_dir / f"step_{step_idx:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "step": step_idx,
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
            },
            step_dir / "ckpt.pt",
        )
        write_sha256sums(step_dir)

    t_start = time.monotonic()
    for step in range(1, args.max_steps + 1):
        if time.monotonic() - t_start >= hard_stop_sec:
            if rank == 0:
                print(f"Reached hard_stop_minutes at step {step}; stopping gracefully.")
            break

        lr_mult = wsd_lr_multiplier(
            step - 1, args.max_steps, float(sched_cfg["warmup_ratio"]), float(sched_cfg["cooldown_ratio"])
        )
        for pg in optimizer.param_groups:
            pg["lr"] = float(opt_cfg["lr"]) * lr_mult

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            x, y = sample_batch(train_arr, mcfg["vocab_size"], micro_bs, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) / grad_accum
            scaler.scale(loss).backward()
            accum_loss += float(loss.item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg["grad_clip"]))
        scaler.step(optimizer)
        scaler.update()

        if rank == 0 and (step % 10 == 0 or step == 1 or step == args.max_steps):
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"step={step}/{args.max_steps} loss={accum_loss:.4f} lr={lr_now:.6e}")
            log_metric({"step": step, "train_loss": round(accum_loss, 4), "lr": lr_now})
        if args.eval_every > 0 and step % args.eval_every == 0:
            evaluate_val(step)
        if args.save_every > 0 and step % args.save_every == 0:
            save_checkpoint(step)

    if args.eval_every <= 0 or args.max_steps % args.eval_every != 0:
        evaluate_val(args.max_steps)
    if args.save_every <= 0 or args.max_steps % args.save_every != 0:
        save_checkpoint(args.max_steps)
    if rank == 0:
        from safetensors.torch import save_file

        st_path = local_dir / "omega-10m-scratch-v0.1.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in raw_model.state_dict().items()}, str(st_path))
        write_sha256sums(local_dir)
    if rank == 0 and not args.skip_sync:
        try:
            sync_to_gdrive(local_dir, remote_target)
        except Exception as exc:
            print(f"WARNING: rclone sync skipped/failed ({exc}); local checkpoints remain in {local_dir}")

    if is_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
