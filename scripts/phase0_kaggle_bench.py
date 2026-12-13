#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Phase 0 Kaggle Accelerator & Rclone Benchmark.
Instantiates the full OMEGA-10M Transformer (RoPE + GQA + SwiGLU + Pre-RMSNorm +
QK-RMSNorm + tied embeddings), asserts exact parameter count against
configs/models/omega-10m.json, runs synchronized FP16/GradScaler/AdamW steps,
verifies deterministic checkpoint kill-and-resume recovery (loss delta < 1e-4),
and optionally syncs artifacts to an existing rclone remote (default: gdrive_models:).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path


def normalize_remote_prefix(remote: str) -> str:
    """Return canonical '<remote>:' prefix."""
    base = remote.split(":", 1)[0].strip() if ":" in remote else remote.strip()
    if not base:
        raise ValueError("rclone remote name cannot be empty")
    return f"{base}:"


def sync_to_gdrive(
    local_dir: Path,
    remote_name: str = "gdrive_models:",
    remote_subdir: str = "omega-foundation/benchmarks/phase0",
) -> None:
    """Verify configured rclone remote exists and copy local_dir without recreating remotes."""
    remote_prefix = normalize_remote_prefix(remote_name)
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

    dest = (
        f"{remote_name.rstrip('/')}/{remote_subdir.lstrip('/')}"
        if ":" in remote_name and remote_name.split(":", 1)[1]
        else f"{remote_prefix}{remote_subdir.lstrip('/')}"
    )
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


def build_omega_model(cfg: dict):
    """Construct full OMEGA-10M Transformer (RoPE + GQA + SwiGLU + QK-RMSNorm + tied emb)."""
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

        def forward(
            self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
        ) -> torch.Tensor:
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
            self.lm_head = (
                None
                if cfg["tie_word_embeddings"]
                else nn.Linear(d, cfg["vocab_size"], bias=False)
            )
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


def collect_gpu_inventory(torch_mod) -> tuple[int, list[dict]]:
    """Return (gpu_count, list of GPU metadata dicts)."""
    if not torch_mod.cuda.is_available():
        return 0, []
    gpus: list[dict] = []
    count = torch_mod.cuda.device_count()
    for idx in range(count):
        props = torch_mod.cuda.get_device_properties(idx)
        gpus.append(
            {
                "index": idx,
                "name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "bf16_supported": bool(props.major >= 8),
            }
        )
    return count, gpus


def run_benchmark(
    cfg: dict, batch_size: int, seq_len: int, steps: int, out_dir: Path
) -> dict:
    """Run synchronized FP16/AdamW benchmark and deterministic checkpoint recovery test."""
    import torch
    import torch.nn.functional as F

    gpu_count, gpus = collect_gpu_inventory(torch)
    device = torch.device("cuda:0" if gpu_count > 0 else "cpu")
    use_fp16 = device.type == "cuda"
    backend = f"cuda:{gpus[0]['name']}" if gpu_count > 0 else "cpu"

    torch.manual_seed(42)
    model = build_omega_model(cfg).to(device)
    verified_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    def train_step(x_in: torch.Tensor, y_in: torch.Tensor) -> float:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            logits = model(x_in)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y_in.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        return float(loss.item())

    # 5 warmup steps
    for _ in range(5):
        tok = torch.randint(0, cfg["vocab_size"], (batch_size, seq_len + 1), device=device)
        train_step(tok[:, :-1], tok[:, 1:])

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(steps):
        tok = torch.randint(0, cfg["vocab_size"], (batch_size, seq_len + 1), device=device)
        last_loss = train_step(tok[:, :-1], tok[:, 1:])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)

    peak_mem_gib = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )
    total_tokens = batch_size * seq_len * steps
    tokens_per_sec = total_tokens / elapsed
    steps_per_sec = steps / elapsed
    t4_single_peak_flops = 65.0e12
    mfu_pct = (6.0 * verified_params * tokens_per_sec) / t4_single_peak_flops * 100.0
    if device.type == "cuda" and mfu_pct >= 100.0:
        raise AssertionError(f"Physically invalid MFU computed: {mfu_pct:.2f}%")

    # Deterministic kill-and-resume checkpoint recovery test
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_gen = torch.Generator(device="cpu").manual_seed(1337)
    eval_tok = torch.randint(0, cfg["vocab_size"], (batch_size, seq_len + 1), generator=eval_gen).to(device)
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
        pre_loss = float(
            F.cross_entropy(
                model(eval_tok[:, :-1]).reshape(-1, cfg["vocab_size"]),
                eval_tok[:, 1:].reshape(-1),
            ).item()
        )

    ckpt_path = out_dir / "recovery_ckpt.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
        },
        ckpt_path,
    )
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # Fresh model + optimizer + scaler restore
    restored_model = build_omega_model(cfg).to(device)
    restored_opt = torch.optim.AdamW(
        restored_model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1
    )
    restored_scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    restored_model.load_state_dict(payload["model"])
    restored_opt.load_state_dict(payload["optimizer"])
    restored_scaler.load_state_dict(payload["scaler"])
    restored_model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
        post_loss = float(
            F.cross_entropy(
                restored_model(eval_tok[:, :-1]).reshape(-1, cfg["vocab_size"]),
                eval_tok[:, 1:].reshape(-1),
            ).item()
        )

    recovery_loss_delta = abs(pre_loss - post_loss)
    if recovery_loss_delta >= 1e-4:
        raise AssertionError(
            f"Checkpoint recovery loss delta too high: {recovery_loss_delta:.6e} >= 1e-4"
        )

    return {
        "model": cfg["name"],
        "verified_params": verified_params,
        "backend": backend,
        "gpu_count": gpu_count,
        "gpus": gpus,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "steps": steps,
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "steps_per_sec": round(steps_per_sec, 3),
        "mfu_pct": round(mfu_pct, 2),
        "peak_mem_gib": round(peak_mem_gib, 3),
        "last_train_loss": round(last_loss, 4),
        "recovery_loss_delta": recovery_loss_delta,
        "recovery_ckpt_sha256": ckpt_sha256,
        "recovery_passed": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="OMEGA Phase 0 Kaggle benchmark")
    parser.add_argument("--config", type=Path, default=Path("configs/models/omega-10m.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--out-dir",
        "--work-dir",
        dest="out_dir",
        type=Path,
        default=Path("/kaggle/working/phase0_bench"),
    )
    parser.add_argument(
        "--rclone-remote",
        default=os.environ.get("OMEGA_RCLONE_REMOTE", "gdrive_models:"),
        help="Configured rclone remote name or prefix (default: gdrive_models:)",
    )
    parser.add_argument(
        "--remote-subdir",
        default="omega-foundation/benchmarks/phase0",
        help="Subdirectory under the rclone remote",
    )
    parser.add_argument("--skip-sync", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    report = run_benchmark(cfg, args.batch_size, args.seq_len, args.steps, args.out_dir)
    print(json.dumps(report, indent=2))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "bench_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(args.out_dir)

    if not args.skip_sync:
        sync_to_gdrive(args.out_dir, args.rclone_remote, args.remote_subdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
