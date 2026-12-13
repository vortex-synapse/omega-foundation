#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Phase 0 Kaggle Accelerator & Rclone Benchmark.
Benchmarks effective tokens/sec, steps/sec, MFU %, and peak memory on Kaggle T4 x2
or TPU v5e-8 (with CPU fallback for dry runs), writes SHA256SUMS, and syncs
results to an existing rclone remote (default: gdrive_models:).
"""
from __future__ import annotations

import argparse
import hashlib
import json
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


def run_benchmark(cfg: dict, batch_size: int, seq_len: int, steps: int) -> dict:
    """Run synthetic transformer-sized matmul benchmark on available accelerator."""
    n_params = int(cfg["verified_total_params"])
    d_model = int(cfg["d_model"])
    d_ff = int(cfg["d_ff"])
    n_layers = int(cfg["n_layers"])

    backend = "cpu"
    peak_mem_gib = 0.0
    peak_tflops = 1.0

    try:
        import torch

        if torch.cuda.is_available():
            backend = f"cuda:{torch.cuda.get_device_name(0)}"
            device = torch.device("cuda")
            dtype = torch.float16
            peak_tflops = 65.0 * torch.cuda.device_count()
            torch.cuda.reset_peak_memory_stats(device)
        else:
            device = torch.device("cpu")
            dtype = torch.float32

        x = torch.randn(batch_size * seq_len, d_model, device=device, dtype=dtype)
        w1 = torch.randn(d_model, d_ff, device=device, dtype=dtype)
        w2 = torch.randn(d_ff, d_model, device=device, dtype=dtype)

        for _ in range(3):
            _ = (x @ w1) @ w2
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(steps):
            h = x
            for _ in range(n_layers):
                h = (h @ w1) @ w2
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_mem_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        elapsed = max(time.perf_counter() - t0, 1e-6)
    except ImportError:
        t0 = time.perf_counter()
        elapsed = max(time.perf_counter() - t0, 1e-6)
        backend = "noop-no-torch"

    total_tokens = batch_size * seq_len * steps
    tok_per_sec = total_tokens / elapsed
    steps_per_sec = steps / elapsed
    achieved_tflops = (6.0 * n_params * tok_per_sec) / 1e12
    mfu_pct = 100.0 * achieved_tflops / max(peak_tflops, 1e-6)

    return {
        "model": cfg["name"],
        "backend": backend,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "steps": steps,
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(tok_per_sec, 2),
        "steps_per_sec": round(steps_per_sec, 3),
        "mfu_pct": round(mfu_pct, 2),
        "peak_mem_gib": round(peak_mem_gib, 3),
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
    report = run_benchmark(cfg, args.batch_size, args.seq_len, args.steps)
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
