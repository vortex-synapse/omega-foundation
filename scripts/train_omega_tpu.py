#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Phase 2 OMEGA-100M Kaggle TPU VM v5e-8 Trainer (torch_xla PJRT).
Runs 8-chip xmp.spawn data-parallel BF16 training with Muon + AdamW, WSD/Cosine LR
schedule, --decay-train-bin switch at --decay-start-step (default 12970 / 15260),
--smoke-steps validation (loss drop, zero NaNs, checkpoint save/reload check),
rank-0 SafeTensors + SHA256SUMS export, and non-fatal rclone sync to gdrive_models:.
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

os.environ.setdefault("PJRT_DEVICE", "TPU")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(PYTHON_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omega_train.muon import build_muon_adamw  # noqa: E402
from train_omega_100m import (  # noqa: E402
    cosine_lr_multiplier,
    prune_old_checkpoints,
    resolve_resume_checkpoint,
)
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train OMEGA-100M on Kaggle TPU v5e-8 (PJRT)")
    parser.add_argument("--train-config", type=Path, default=Path("configs/training/phase2_100m_muon.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/models/omega-100m-48k.json"))
    parser.add_argument("--train-bin", type=Path, default=Path("/tmp/omega_data/train_stable.bin"))
    parser.add_argument("--decay-train-bin", type=Path, default=Path("/tmp/omega_data/decay.bin"))
    parser.add_argument("--val-bin", type=Path, default=Path("/tmp/omega_data/val.bin"))
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/run_omega_100m_v2"))
    parser.add_argument("--export-name", default="omega-100m-scratch-v0.2.safetensors")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--lr-schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--max-steps", type=int, default=15260)
    parser.add_argument("--decay-start-step", type=int, default=12970)
    parser.add_argument("--smoke-steps", type=int, default=0, help="If >0, run smoke test with loss-drop & reload checks")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-chip micro-batch size (8 chips * 8 * 2048 = 131,072 tok/step)")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--allow-custom-batch", action="store_true", help="Bypass 131,072 tok/step batch assertion")
    parser.add_argument("--hard-stop-minutes", type=float, default=None, help="Override hard_stop_minutes from YAML")
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep-last-k", type=int, default=2)
    parser.add_argument("--nprocs", type=int, default=0, help="TPU processes (0 = PJRT auto-detect 8 chips)")
    parser.add_argument("--resume", default="", help="Checkpoint path, dir, or 'auto'")
    parser.add_argument(
        "--rclone-dest",
        "--rclone-remote",
        dest="rclone_dest",
        default=os.environ.get("OMEGA_RCLONE_REMOTE", "gdrive_models:omega-foundation/checkpoints/omega-100m-v2"),
    )
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _tpu_worker(index: int, args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
    import yaml

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    tcfg = yaml.safe_load(args.train_config.read_text(encoding="utf-8"))
    mcfg = json.loads(args.config.read_text(encoding="utf-8"))
    hw_cfg = tcfg["tpu_v5e_8"]
    opt_cfg = tcfg["optimizer"]
    sched_cfg = tcfg["schedule"]

    device = xm.xla_device()
    rank = xm.get_ordinal()
    world_size = xm.xrt_world_size()
    is_master = xm.is_master_ordinal(local=False)

    seq_len = int(hw_cfg["seq_len"])
    micro_bs = int(args.batch_size)
    grad_accum = int(args.grad_accum)
    global_tokens = assert_global_batch_tokens(
        micro_bs, grad_accum, world_size, seq_len, expected=131_072, allow_custom=args.allow_custom_batch
    )
    effective_steps = args.smoke_steps if args.smoke_steps > 0 else args.max_steps
    local_dir = args.out_dir
    if is_master:
        local_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[tpu] world_size={world_size} model={mcfg['name']} params={mcfg['verified_total_params']:,} "
            f"global_toks/step={global_tokens:,} steps={effective_steps}",
            flush=True,
        )

    raw_model = build_omega_model(mcfg).to(device=device, dtype=torch.bfloat16)
    muon_lr = float(opt_cfg.get("muon_lr", 3e-3))
    adamw_lr = float(opt_cfg.get("adamw_lr", 3e-4))
    wd = float(opt_cfg.get("weight_decay", 0.1))

    if args.optimizer == "muon":
        optimizer = build_muon_adamw(
            raw_model,
            muon_lr=muon_lr,
            adamw_lr=adamw_lr,
            weight_decay=wd,
            momentum=float(opt_cfg.get("momentum", 0.95)),
            ns_steps=int(opt_cfg.get("ns_steps", 5)),
        )
    else:
        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=adamw_lr,
            betas=tuple(opt_cfg.get("betas", [0.9, 0.95])),
            weight_decay=wd,
        )

    base_lrs = [
        (pg.get("kind", "adamw"), float(pg["lr"]), float(pg.get("adamw_lr", pg["lr"])))
        for pg in optimizer.param_groups
    ]

    start_step = 1
    tokens_seen = 0
    rng = np.random.default_rng(42 + rank)
    val_rng = np.random.default_rng(1042 + rank)
    resume_ckpt = resolve_resume_checkpoint(args.resume, local_dir)
    if resume_ckpt is not None:
        payload = torch.load(resume_ckpt, map_location="cpu", weights_only=True)
        raw_model.load_state_dict({k: v.to(dtype=torch.bfloat16) for k, v in payload["model"].items()})
        optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload.get("step", 0)) + 1
        tokens_seen = int(payload.get("tokens_seen", 0))
        if isinstance(payload.get("rng_states"), dict):
            rng, val_rng = restore_rng_states(payload["rng_states"], rank=rank)
        if is_master:
            print(f"[tpu] Resumed from {resume_ckpt} at step {start_step} (tokens_seen={tokens_seen:,})", flush=True)

    train_arr = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    decay_arr = np.memmap(args.decay_train_bin, dtype=np.uint16, mode="r") if args.decay_train_bin and args.decay_train_bin.is_file() else None
    val_arr = np.memmap(args.val_bin, dtype=np.uint16, mode="r") if args.val_bin and args.val_bin.is_file() else None

    metrics_path = local_dir / "metrics.jsonl"
    hard_stop_min = args.hard_stop_minutes if args.hard_stop_minutes is not None else hw_cfg.get("hard_stop_minutes", 495)
    hard_stop_sec = float(hard_stop_min) * 60.0

    def log_metric(rec: dict) -> None:
        if not is_master:
            return
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

    def evaluate_val(step_idx: int) -> None:
        if val_arr is None:
            return
        raw_model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for _ in range(args.eval_batches):
                vx, vy = sample_batch(val_arr, mcfg["vocab_size"], micro_bs, seq_len, val_rng, device)
                vlogits = raw_model(vx)
                vloss = F.cross_entropy(vlogits.float().reshape(-1, vlogits.size(-1)), vy.reshape(-1))
                xm.mark_step()
                losses.append(float(vloss.item()))
        raw_model.train()
        if is_master:
            val_loss = sum(losses) / max(len(losses), 1)
            val_ppl = math.exp(min(val_loss, 20.0))
            print(f"step={step_idx}/{effective_steps} val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}", flush=True)
            log_metric({"step": step_idx, "val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2)})

    def save_checkpoint(step_idx: int) -> Path | None:
        xm.mark_step()
        if not is_master:
            xm.rendezvous("ckpt_barrier")
            return None
        step_dir = local_dir / f"step_{step_idx:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        cpu_model = to_cpu_tree(raw_model.state_dict())
        cpu_opt = to_cpu_tree(optimizer.state_dict())
        torch.save(
            {
                "step": step_idx,
                "tokens_seen": tokens_seen,
                "rng_states": capture_rng_states(rng, val_rng),
                "model": cpu_model,
                "optimizer": cpu_opt,
            },
            step_dir / "ckpt.pt",
        )
        if metrics_path.is_file():
            shutil.copy2(metrics_path, step_dir / "metrics.jsonl")
        write_sha256sums(step_dir)
        print(f"Saved TPU checkpoint: {step_dir}", flush=True)
        if not args.skip_sync:
            try:
                sync_to_gdrive(step_dir, f"{args.rclone_dest.rstrip('/')}/{step_dir.name}")
                if metrics_path.is_file():
                    sync_to_gdrive(metrics_path, args.rclone_dest)
            except Exception as exc:
                print(f"WARNING: rclone sync failed ({exc}); checkpoint kept at {step_dir}", flush=True)
        removed = prune_old_checkpoints(local_dir, args.keep_last_k)
        if removed:
            print(f"Pruned older checkpoints: {removed}", flush=True)
        xm.rendezvous("ckpt_barrier")
        return step_dir

    t_start = time.monotonic()
    first_loss: float | None = None
    last_loss: float | None = None
    switched_to_decay = False
    stopped_early = False
    last_completed_step = start_step - 1

    for step in range(start_step, effective_steps + 1):
        should_stop = (time.monotonic() - t_start) >= hard_stop_sec
        if world_size > 1:
            should_stop = bool(xm.mesh_reduce("hard_stop", int(should_stop), max))
        if should_stop:
            stopped_early = True
            last_completed_step = step - 1
            if is_master:
                print(
                    f"[tpu] Reached hard_stop_minutes at step {step} "
                    f"(last_completed_step={last_completed_step}); stopping safely.",
                    flush=True,
                )
            if last_completed_step >= start_step:
                save_checkpoint(last_completed_step)
            elif is_master and not args.skip_sync and metrics_path.is_file():
                try:
                    sync_to_gdrive(metrics_path, args.rclone_dest)
                except Exception as exc:
                    print(f"WARNING: hard-stop rclone sync failed ({exc})", flush=True)
            return

        if args.lr_schedule == "cosine":
            lr_mult = cosine_lr_multiplier(step - 1, args.max_steps, float(sched_cfg["warmup_ratio"]))
        else:
            cooldown_ratio = max((args.max_steps - args.decay_start_step) / max(args.max_steps, 1), 1e-6)
            lr_mult = wsd_lr_multiplier(
                step - 1, args.max_steps, float(sched_cfg["warmup_ratio"]), cooldown_ratio
            )
        for pg, (_, base_lr, base_adamw_lr) in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = base_lr * lr_mult
            if "adamw_lr" in pg:
                pg["adamw_lr"] = base_adamw_lr * lr_mult

        active_arr = decay_arr if (decay_arr is not None and step > args.decay_start_step) else train_arr
        if decay_arr is not None and step > args.decay_start_step and not switched_to_decay:
            switched_to_decay = True
            if is_master:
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
            logits = raw_model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)) / grad_accum
            loss.backward()
            xm.mark_step()
            accum_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(opt_cfg["grad_clip"]))
        xm.optimizer_step(optimizer)
        xm.mark_step()

        if not math.isfinite(accum_loss):
            raise RuntimeError(f"Non-finite loss {accum_loss} detected at step {step}")
        if first_loss is None:
            first_loss = accum_loss
        last_loss = accum_loss

        tokens_seen += global_tokens
        last_completed_step = step

        if is_master and (step % 10 == 0 or step == 1 or step == effective_steps):
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"step={step}/{effective_steps} loss={accum_loss:.4f} lr={lr_now:.6e}", flush=True)
            log_metric({"step": step, "tokens_seen": tokens_seen, "train_loss": round(accum_loss, 4), "lr": lr_now})
        if args.eval_every > 0 and step % args.eval_every == 0:
            evaluate_val(step)
        if args.save_every > 0 and step % args.save_every == 0:
            save_checkpoint(step)

    if stopped_early:
        return

    if args.eval_every <= 0 or effective_steps % args.eval_every != 0:
        evaluate_val(effective_steps)
    last_ckpt_dir = save_checkpoint(effective_steps)

    if args.smoke_steps > 0 and is_master:
        assert first_loss is not None and last_loss is not None
        print(f"[smoke] loss progression: {first_loss:.4f} -> {last_loss:.4f}", flush=True)
        if last_loss >= first_loss:
            raise AssertionError(f"Smoke test did not reduce loss: {first_loss:.4f} -> {last_loss:.4f}")
        assert last_ckpt_dir is not None
        probe_x, probe_y = sample_batch(val_arr if val_arr is not None else train_arr, mcfg["vocab_size"], 2, seq_len, val_rng, torch.device("cpu"))
        raw_model.eval()
        with torch.no_grad():
            pre_cpu = build_omega_model(mcfg).to(dtype=torch.bfloat16)
            pre_cpu.load_state_dict({k: v.detach().cpu() for k, v in raw_model.state_dict().items()})
            pre_loss = float(F.cross_entropy(pre_cpu(probe_x).float().reshape(-1, mcfg["vocab_size"]), probe_y.reshape(-1)).item())
            reloaded = build_omega_model(mcfg).to(dtype=torch.bfloat16)
            ckpt_payload = torch.load(last_ckpt_dir / "ckpt.pt", map_location="cpu", weights_only=True)
            reloaded.load_state_dict(ckpt_payload["model"])
            post_loss = float(F.cross_entropy(reloaded(probe_x).float().reshape(-1, mcfg["vocab_size"]), probe_y.reshape(-1)).item())
        delta = abs(pre_loss - post_loss)
        print(f"[smoke] reload loss delta={delta:.6e}", flush=True)
        if delta >= 1e-3:
            raise AssertionError(f"Smoke reload loss delta {delta:.6e} >= 1e-3")

    if is_master:
        from safetensors.torch import save_file

        st_path = local_dir / args.export_name
        save_file({k: v.detach().cpu().contiguous() for k, v in raw_model.state_dict().items()}, str(st_path))
        write_sha256sums(local_dir)
        if not args.skip_sync:
            try:
                sync_to_gdrive(local_dir, args.rclone_dest)
            except Exception as exc:
                print(f"WARNING: final rclone sync failed ({exc}); artifacts kept in {local_dir}", flush=True)


def main() -> int:
    args = parse_args()
    mcfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.dry_run:
        print(
            json.dumps(
                {
                    "model": mcfg["name"],
                    "verified_total_params": mcfg["verified_total_params"],
                    "device_type": "tpu_v5e_8",
                    "dtype": "bfloat16",
                    "optimizer": args.optimizer,
                    "lr_schedule": args.lr_schedule,
                    "max_steps": args.max_steps,
                    "decay_start_step": args.decay_start_step,
                    "smoke_steps": args.smoke_steps,
                    "rclone_dest": args.rclone_dest,
                    "remote_prefix": normalize_remote_prefix(args.rclone_dest),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    for fp in (args.train_bin, args.decay_train_bin, args.val_bin):
        if fp is not None and not fp.is_file():
            raise FileNotFoundError(f"Missing required shard: {fp}")

    import torch_xla.distributed.xla_multiprocessing as xmp  # type: ignore[import-not-found]

    nprocs = args.nprocs if args.nprocs > 0 else None
    xmp.spawn(_tpu_worker, args=(args,), nprocs=nprocs, start_method="fork")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
