#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Phase 2 OMEGA-100M Training Script.
Supports configs/models/omega-100m-48k.json (99.68M params), Muon + AdamW hybrid
or pure AdamW, activation checkpointing (--grad-checkpointing), Dual-T4 DDP
(`torchrun --nproc_per_node=2`), and optional PyTorch/XLA TPU v5e-8 mode
(--device-type tpu). Exports SafeTensors + SHA256SUMS and syncs to gdrive_models:.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(PYTHON_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omega_train.muon import build_muon_adamw  # noqa: E402
from train_omega_10m import (  # noqa: E402
    assert_global_batch_tokens,
    build_omega_model,
    capture_rng_states,
    normalize_remote_prefix,
    restore_rng_states,
    sample_batch,
    sync_to_gdrive,
    to_cpu_tree,
    write_sha256sums,
    wsd_lr_multiplier,
)


def apply_grad_checkpointing(raw_model) -> None:
    """Wrap each OmegaBlock forward with non-reentrant activation checkpointing."""
    import torch.utils.checkpoint as cp

    for layer in raw_model.layers:
        orig_forward = layer.forward

        def make_ckpt_forward(fn):
            def ckpt_forward(x, cos, sin):
                return cp.checkpoint(fn, x, cos, sin, use_reentrant=False)

            return ckpt_forward

        layer.forward = make_ckpt_forward(orig_forward)


def cosine_lr_multiplier(
    step: int, total_steps: int, warmup_ratio: float, min_lr_ratio: float = 0.1
) -> float:
    """Cosine decay learning-rate multiplier in [min_lr_ratio, 1.0]."""
    warmup_steps = max(int(total_steps * warmup_ratio), 1)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


def resolve_resume_checkpoint(resume_arg: str, local_dir: Path) -> Path | None:
    """Resolve explicit checkpoint path, directory, or 'auto' to latest step_*/ckpt.pt."""
    if not resume_arg:
        return None
    if resume_arg == "auto":
        candidates = sorted(local_dir.glob("step_*/ckpt.pt"))
        return candidates[-1] if candidates else None
    p = Path(resume_arg)
    if p.is_dir():
        cand = p / "ckpt.pt"
        if cand.is_file():
            return cand
        candidates = sorted(p.glob("step_*/ckpt.pt"))
        return candidates[-1] if candidates else None
    if not p.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {p}")
    return p


def prune_old_checkpoints(local_dir: Path, keep_last_k: int) -> list[str]:
    """Remove oldest step_* checkpoint directories beyond keep_last_k."""
    if keep_last_k <= 0:
        return []
    step_dirs = sorted(p for p in local_dir.glob("step_*") if p.is_dir())
    removed: list[str] = []
    if len(step_dirs) > keep_last_k:
        for old_dir in step_dirs[: len(step_dirs) - keep_last_k]:
            shutil.rmtree(old_dir, ignore_errors=True)
            removed.append(old_dir.name)
    return removed


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Train OMEGA-100M (Phase 2)")
    parser.add_argument(
        "--train-config",
        type=Path,
        default=Path("configs/training/phase2_100m_muon.yaml"),
    )
    parser.add_argument("--config", type=Path, default=None, help="Override model config JSON")
    parser.add_argument("--train-bin", type=Path, default=None, help="Path to uint16 train.bin")
    parser.add_argument("--decay-train-bin", type=Path, default=None, help="Optional decay.bin for WSD cooldown")
    parser.add_argument("--decay-start-step", type=int, default=None, help="Step after which decay-train-bin activates (default: 85%% of max-steps)")
    parser.add_argument("--val-bin", type=Path, default=None, help="Path to uint16 val.bin")
    parser.add_argument("--out-dir", type=Path, default=None, help="Checkpoint output directory")
    parser.add_argument("--export-name", default="omega-100m-scratch-v0.1.safetensors", help="Final SafeTensors filename")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default=None)
    parser.add_argument("--lr-schedule", choices=["wsd", "cosine"], default=None)
    parser.add_argument("--device-type", choices=["cuda", "tpu"], default="cuda")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--resume", default="", help="Checkpoint path, dir, or 'auto' to resume")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--allow-custom-batch", action="store_true", help="Bypass 131,072 tok/step batch assertion")
    parser.add_argument("--hard-stop-minutes", type=float, default=None, help="Override hard_stop_minutes from YAML")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument(
        "--keep-last-k",
        type=int,
        default=2,
        help="Keep only the latest K local step_* checkpoint directories (default: 2)",
    )
    parser.add_argument(
        "--rclone-remote",
        "--rclone-dest",
        dest="rclone_remote",
        default=os.environ.get("OMEGA_RCLONE_REMOTE", ""),
        help="Override rclone remote target (default: gdrive_models:omega-foundation/checkpoints/omega-100m)",
    )
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import yaml

    tcfg = yaml.safe_load(args.train_config.read_text(encoding="utf-8"))
    model_cfg_path = args.config or Path(tcfg["model_config"])
    mcfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))

    opt_cfg = tcfg["optimizer"]
    opt_name = args.optimizer or opt_cfg.get("name", "muon")
    hw_cfg = tcfg["tpu_v5e_8"] if args.device_type == "tpu" else tcfg["t4_x2"]
    use_ckpt = args.grad_checkpointing or bool(hw_cfg.get("grad_checkpointing", False))

    ckpt_cfg = tcfg.get("checkpoint", {})
    remote_target = args.rclone_remote.strip() or ckpt_cfg.get(
        "rclone_remote", "gdrive_models:omega-foundation/checkpoints/omega-100m"
    )
    if ":" not in remote_target:
        remote_target = f"{normalize_remote_prefix(remote_target)}omega-foundation/checkpoints/omega-100m"

    if args.dry_run:
        print(
            json.dumps(
                {
                    "model": mcfg["name"],
                    "verified_total_params": mcfg["verified_total_params"],
                    "optimizer": opt_name,
                    "device_type": args.device_type,
                    "grad_checkpointing": use_ckpt,
                    "rclone_remote": remote_target,
                    "remote_prefix": normalize_remote_prefix(remote_target),
                    "keep_last_k": args.keep_last_k,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.train_bin is not None and not args.train_bin.is_file():
        raise FileNotFoundError(f"Missing --train-bin shard: {args.train_bin}")
    if args.decay_train_bin is not None and not args.decay_train_bin.is_file():
        raise FileNotFoundError(f"Missing --decay-train-bin shard: {args.decay_train_bin}")
    if args.val_bin is not None and not args.val_bin.is_file():
        raise FileNotFoundError(f"Missing --val-bin shard: {args.val_bin}")

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP

    xm = None
    if args.device_type == "tpu":
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        device = xm.xla_device()
        rank = xm.get_ordinal()
        world_size = xm.xrt_world_size()
        is_ddp = False
        use_fp16 = False
        amp_dtype = torch.bfloat16
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        is_ddp = world_size > 1
        if is_ddp:
            dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        use_fp16 = device.type == "cuda" and hw_cfg.get("precision") == "fp16_grad_scaler"
        amp_dtype = torch.float16 if use_fp16 else torch.bfloat16

    raw_model = build_omega_model(mcfg).to(device)
    if use_ckpt and args.device_type != "tpu":
        apply_grad_checkpointing(raw_model)
    model = DDP(raw_model, device_ids=[int(os.environ.get("LOCAL_RANK", "0"))]) if (is_ddp and device.type == "cuda") else raw_model

    muon_lr = float(opt_cfg.get("muon_lr", 3e-3))
    adamw_lr = float(opt_cfg.get("adamw_lr", 3e-4))
    wd = float(opt_cfg.get("weight_decay", 0.1))
    if opt_name == "muon":
        optimizer = build_muon_adamw(
            model,
            muon_lr=muon_lr,
            adamw_lr=adamw_lr,
            weight_decay=wd,
            momentum=float(opt_cfg.get("momentum", 0.95)),
            ns_steps=int(opt_cfg.get("ns_steps", 5)),
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=adamw_lr,
            betas=tuple(opt_cfg.get("betas", [0.9, 0.95])),
            weight_decay=wd,
        )

    base_lrs = [
        (pg.get("kind", "adamw"), float(pg["lr"]), float(pg.get("adamw_lr", pg["lr"])))
        for pg in optimizer.param_groups
    ]
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_fp16 else None

    micro_bs = int(args.batch_size or hw_cfg["micro_batch_size"])
    grad_accum = int(args.grad_accum or hw_cfg["grad_accum_steps"])
    seq_len = int(hw_cfg["seq_len"])
    global_tokens = assert_global_batch_tokens(
        micro_bs, grad_accum, world_size, seq_len, expected=131_072, allow_custom=args.allow_custom_batch
    )
    sched_cfg = tcfg["schedule"]
    lr_sched_type = args.lr_schedule or sched_cfg.get("type", "wsd")
    hard_stop_min = args.hard_stop_minutes if args.hard_stop_minutes is not None else hw_cfg.get("hard_stop_minutes", 675)
    hard_stop_sec = float(hard_stop_min) * 60.0
    local_dir = args.out_dir or Path(ckpt_cfg.get("local_dir", "/kaggle/working/run_omega_100m_v01"))
    if rank == 0:
        local_dir.mkdir(parents=True, exist_ok=True)

    start_step = 1
    tokens_seen = 0
    rng = np.random.default_rng(42 + rank)
    val_rng = np.random.default_rng(1042 + rank)
    resume_ckpt = resolve_resume_checkpoint(args.resume, local_dir)
    if resume_ckpt is not None:
        payload = torch.load(resume_ckpt, map_location="cpu", weights_only=True)
        raw_model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        if "scaler" in payload and scaler is not None:
            scaler.load_state_dict(payload["scaler"])
        start_step = int(payload.get("step", 0)) + 1
        tokens_seen = int(payload.get("tokens_seen", 0))
        if isinstance(payload.get("rng_states"), dict):
            rng, val_rng = restore_rng_states(payload["rng_states"], rank=rank)
        if rank == 0:
            print(f"Resumed from {resume_ckpt} at step {start_step} (tokens_seen={tokens_seen:,})", flush=True)

    train_arr = np.memmap(args.train_bin, dtype=np.uint16, mode="r") if args.train_bin is not None else None
    decay_arr = np.memmap(args.decay_train_bin, dtype=np.uint16, mode="r") if args.decay_train_bin is not None else None
    decay_start_step = args.decay_start_step if args.decay_start_step is not None else int(args.max_steps * 0.85)
    switched_to_decay = False
    val_arr = np.memmap(args.val_bin, dtype=np.uint16, mode="r") if args.val_bin is not None else None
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
                if args.device_type == "tpu":
                    with torch.amp.autocast("xla", dtype=torch.bfloat16):
                        vlogits = raw_model(vx)
                        vloss = F.cross_entropy(vlogits.reshape(-1, vlogits.size(-1)), vy.reshape(-1))
                else:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_fp16):
                        vlogits = raw_model(vx)
                        vloss = F.cross_entropy(vlogits.reshape(-1, vlogits.size(-1)), vy.reshape(-1))
                losses.append(float(vloss.item()))
        raw_model.train()
        val_loss = sum(losses) / max(len(losses), 1)
        val_ppl = math.exp(min(val_loss, 20.0))
        print(f"step={step_idx}/{args.max_steps} val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}", flush=True)
        log_metric({"step": step_idx, "val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2)})

    def save_checkpoint(step_idx: int) -> None:
        if rank != 0:
            return
        if xm is not None:
            xm.mark_step()
        step_dir = local_dir / f"step_{step_idx:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        cpu_model = to_cpu_tree(raw_model.state_dict())
        payload = {
            "step": step_idx,
            "tokens_seen": tokens_seen,
            "rng_states": capture_rng_states(rng, val_rng),
            "model": cpu_model,
            "optimizer": to_cpu_tree(optimizer.state_dict()),
        }
        if scaler is not None:
            payload["scaler"] = scaler.state_dict()
        torch.save(payload, step_dir / "ckpt.pt")
        if metrics_path.is_file():
            shutil.copy2(metrics_path, step_dir / "metrics.jsonl")
        write_sha256sums(step_dir)
        print(f"Saved checkpoint: {step_dir}", flush=True)

        if not args.skip_sync:
            step_remote = f"{remote_target.rstrip('/')}/{step_dir.name}"
            try:
                sync_to_gdrive(step_dir, step_remote)
                if metrics_path.is_file():
                    sync_to_gdrive(metrics_path, remote_target)
                print(f"Synced {step_dir.name} + metrics.jsonl -> {remote_target}", flush=True)
            except Exception as exc:
                print(
                    f"WARNING: per-checkpoint rclone sync skipped/failed ({exc}); local checkpoint remains in {step_dir}",
                    flush=True,
                )

        removed = prune_old_checkpoints(local_dir, args.keep_last_k)
        if removed:
            print(f"Pruned older local checkpoints: {removed} (keep_last_k={args.keep_last_k})", flush=True)

    t_start = time.monotonic()
    stopped_early = False
    last_completed_step = start_step - 1
    for step in range(start_step, args.max_steps + 1):
        should_stop = (time.monotonic() - t_start) >= hard_stop_sec
        if is_ddp:
            stop_flag = torch.tensor([1 if should_stop else 0], dtype=torch.int32, device=device)
            dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
            should_stop = bool(stop_flag.item())
        if should_stop:
            stopped_early = True
            last_completed_step = step - 1
            if rank == 0:
                print(
                    f"Reached hard_stop_minutes at step {step} (last_completed_step={last_completed_step}); stopping cleanly.",
                    flush=True,
                )
            if last_completed_step >= start_step:
                save_checkpoint(last_completed_step)
            elif rank == 0 and not args.skip_sync and metrics_path.is_file():
                try:
                    sync_to_gdrive(metrics_path, remote_target)
                except Exception as exc:
                    print(f"WARNING: hard-stop rclone sync skipped/failed ({exc})", flush=True)
            if is_ddp:
                dist.destroy_process_group()
            return 0

        if lr_sched_type == "cosine":
            lr_mult = cosine_lr_multiplier(step - 1, args.max_steps, float(sched_cfg["warmup_ratio"]))
        else:
            cooldown_ratio = max((args.max_steps - decay_start_step) / max(args.max_steps, 1), 1e-6) if args.decay_train_bin is not None else float(sched_cfg["cooldown_ratio"])
            lr_mult = wsd_lr_multiplier(
                step - 1, args.max_steps, float(sched_cfg["warmup_ratio"]), cooldown_ratio
            )
        for pg, (_, base_lr, base_adamw_lr) in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = base_lr * lr_mult
            if "adamw_lr" in pg:
                pg["adamw_lr"] = base_adamw_lr * lr_mult

        active_arr = decay_arr if (decay_arr is not None and step > decay_start_step) else train_arr
        if decay_arr is not None and step > decay_start_step and not switched_to_decay:
            switched_to_decay = True
            if rank == 0:
                print(f"[phase] Switched training shard to decay.bin at step {step}/{args.max_steps}", flush=True)

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            x, y = sample_batch(
                active_arr,
                mcfg["vocab_size"],
                micro_bs,
                seq_len,
                rng,
                device,
                rank=rank,
                world_size=world_size,
            )
            if args.device_type == "tpu":
                with torch.amp.autocast("xla", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) / grad_accum
                loss.backward()
            else:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_fp16):
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) / grad_accum
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            accum_loss += float(loss.item())

        if args.device_type == "tpu" and xm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg["grad_clip"]))
            xm.optimizer_step(optimizer)
            xm.mark_step()
        elif scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg["grad_clip"]))
            optimizer.step()

        tokens_seen += global_tokens
        last_completed_step = step

        if rank == 0 and (step % 10 == 0 or step == 1 or step == args.max_steps):
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"step={step}/{args.max_steps} loss={accum_loss:.4f} lr={lr_now:.6e}", flush=True)
            log_metric({"step": step, "tokens_seen": tokens_seen, "train_loss": round(accum_loss, 4), "lr": lr_now})
        if args.eval_every > 0 and step % args.eval_every == 0:
            evaluate_val(step)
        if args.save_every > 0 and step % args.save_every == 0:
            save_checkpoint(step)

    if stopped_early:
        if is_ddp:
            dist.destroy_process_group()
        return 0

    if args.eval_every <= 0 or args.max_steps % args.eval_every != 0:
        evaluate_val(args.max_steps)
    if args.save_every <= 0 or args.max_steps % args.save_every != 0:
        save_checkpoint(args.max_steps)

    if rank == 0:
        from safetensors.torch import save_file

        st_path = local_dir / args.export_name
        save_file({k: v.detach().cpu().contiguous() for k, v in raw_model.state_dict().items()}, str(st_path))
        write_sha256sums(local_dir)
        if not args.skip_sync:
            try:
                sync_to_gdrive(local_dir, remote_target)
            except Exception as exc:
                print(f"WARNING: rclone sync skipped/failed ({exc}); local checkpoints remain in {local_dir}", flush=True)

    if is_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
