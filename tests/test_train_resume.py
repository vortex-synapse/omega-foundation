"""Unit tests for global batch validation, rank sharding, and 4-step CPU kill/resume parity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_omega_10m as t10  # noqa: E402
import train_omega_100m as t100  # noqa: E402
import verify_model_specs as vms  # noqa: E402


def test_global_batch_assertion() -> None:
    assert t10.assert_global_batch_tokens(4, 8, 2, 2048) == 131_072
    assert t10.assert_global_batch_tokens(8, 1, 8, 2048) == 131_072
    with pytest.raises(AssertionError):
        t10.assert_global_batch_tokens(4, 16, 2, 2048)
    with pytest.raises(AssertionError):
        t10.assert_global_batch_tokens(16, 4, 8, 2048)
    assert t10.assert_global_batch_tokens(2, 1, 1, 16, allow_custom=True) == 32


def test_sample_batch_disjoint_rank_sharding(tmp_path: Path) -> None:
    shard = tmp_path / "seq.bin"
    arr = np.arange(1000, dtype=np.uint16)
    arr.tofile(shard)
    mm = np.memmap(shard, dtype=np.uint16, mode="r")

    seq_len = 16
    max_start = len(mm) - seq_len - 1
    span = max_start // 2

    rng0 = np.random.default_rng(42)
    rng1 = np.random.default_rng(43)
    x0, _ = t10.sample_batch(mm, 1024, 64, seq_len, rng0, torch.device("cpu"), rank=0, world_size=2)
    x1, _ = t10.sample_batch(mm, 1024, 64, seq_len, rng1, torch.device("cpu"), rank=1, world_size=2)

    starts0 = x0[:, 0].numpy()
    starts1 = x1[:, 0].numpy()
    assert int(starts0.min()) >= 0 and int(starts0.max()) < span
    assert int(starts1.min()) >= span and int(starts1.max()) < max_start


def test_to_cpu_tree_detaches() -> None:
    p = torch.nn.Parameter(torch.ones(2, 2))
    out = t10.to_cpu_tree({"state": [(p * 2.0, 5)]})
    tensor_out, int_out = out["state"][0]
    assert int_out == 5
    assert tensor_out.device.type == "cpu"
    assert tensor_out.requires_grad is False


def test_cpu_4step_hard_stop_and_resume_parity(tmp_path: Path, monkeypatch) -> None:
    from safetensors.torch import load_file

    mcfg = {
        "name": "OMEGA-TEST-TINY",
        "vocab_size": 128,
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 2,
        "n_kv_heads": 2,
        "d_ff": 64,
        "max_seq_len": 16,
        "tie_word_embeddings": True,
        "attention": {"type": "GQA", "qk_norm": True, "rope_theta": 10000.0},
        "norm": {"type": "RMSNorm", "eps": 1e-6},
    }
    total_params, _ = vms.exact_params(mcfg)
    mcfg["verified_total_params"] = total_params
    model_cfg_path = tmp_path / "model.json"
    model_cfg_path.write_text(json.dumps(mcfg), encoding="utf-8")

    tcfg_path = tmp_path / "train.yaml"
    tcfg_path.write_text(
        "\n".join(
            [
                f"model_config: {model_cfg_path.as_posix()}",
                "optimizer:",
                "  name: muon",
                "  muon_lr: 3.0e-3",
                "  adamw_lr: 3.0e-4",
                "  momentum: 0.95",
                "  ns_steps: 5",
                "  betas: [0.9, 0.95]",
                "  weight_decay: 0.1",
                "  grad_clip: 1.0",
                "schedule:",
                "  type: wsd",
                "  warmup_ratio: 0.25",
                "  cooldown_ratio: 0.25",
                "t4_x2:",
                "  precision: fp32",
                "  grad_checkpointing: false",
                "  seq_len: 16",
                "  micro_batch_size: 2",
                "  grad_accum_steps: 1",
                "  hard_stop_minutes: 60",
            ]
        ),
        encoding="utf-8",
    )

    data_rng = np.random.default_rng(123)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    data_rng.integers(0, 128, size=2048, dtype=np.uint16).tofile(train_bin)
    data_rng.integers(0, 128, size=512, dtype=np.uint16).tofile(val_bin)

    import random

    base_dir = tmp_path / "run_base"
    base_args = [
        "train_omega_100m.py",
        "--config",
        str(model_cfg_path),
        "--train-config",
        str(tcfg_path),
        "--train-bin",
        str(train_bin),
        "--val-bin",
        str(val_bin),
        "--out-dir",
        str(base_dir),
        "--max-steps",
        "4",
        "--eval-every",
        "4",
        "--save-every",
        "2",
        "--allow-custom-batch",
        "--skip-sync",
    ]
    random.seed(999)
    torch.manual_seed(999)
    monkeypatch.setattr(sys, "argv", base_args)
    assert t100.main() == 0
    base_metrics = [json.loads(line) for line in (base_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    base_weights = load_file(str(base_dir / "omega-100m-scratch-v0.1.safetensors"))

    split_dir = tmp_path / "run_split"
    clock_calls = 0

    def fake_monotonic() -> float:
        nonlocal clock_calls
        clock_calls += 1
        # call 1: t_start; call 2: step 1 check; call 3: step 2 check; call 4: step 3 check -> trigger hard stop
        return 0.0 if clock_calls <= 3 else 120.0

    random.seed(999)
    torch.manual_seed(999)
    monkeypatch.setattr(t100.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_omega_100m.py",
            "--config",
            str(model_cfg_path),
            "--train-config",
            str(tcfg_path),
            "--train-bin",
            str(train_bin),
            "--val-bin",
            str(val_bin),
            "--out-dir",
            str(split_dir),
            "--max-steps",
            "4",
            "--eval-every",
            "4",
            "--save-every",
            "10",
            "--hard-stop-minutes",
            "1.0",
            "--allow-custom-batch",
            "--skip-sync",
        ],
    )
    assert t100.main() == 0

    assert (split_dir / "step_000002" / "ckpt.pt").is_file()
    assert not (split_dir / "step_000004").exists()
    assert not (split_dir / "omega-100m-scratch-v0.1.safetensors").exists()
    ckpt2 = torch.load(split_dir / "step_000002" / "ckpt.pt", map_location="cpu", weights_only=True)
    assert ckpt2["step"] == 2
    assert ckpt2["tokens_seen"] == 64
    assert {"np_rng", "val_rng", "torch", "python_random"}.issubset(ckpt2["rng_states"].keys())

    monkeypatch.setattr(t100.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_omega_100m.py",
            "--config",
            str(model_cfg_path),
            "--train-config",
            str(tcfg_path),
            "--train-bin",
            str(train_bin),
            "--val-bin",
            str(val_bin),
            "--out-dir",
            str(split_dir),
            "--max-steps",
            "4",
            "--eval-every",
            "4",
            "--save-every",
            "2",
            "--resume",
            "auto",
            "--allow-custom-batch",
            "--skip-sync",
        ],
    )
    assert t100.main() == 0

    split_metrics = [json.loads(line) for line in (split_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    split_weights = load_file(str(split_dir / "omega-100m-scratch-v0.1.safetensors"))
    ckpt4 = torch.load(split_dir / "step_000004" / "ckpt.pt", map_location="cpu", weights_only=True)
    assert ckpt4["tokens_seen"] == 128

    base_train_losses = {r["step"]: r["train_loss"] for r in base_metrics if "train_loss" in r}
    split_train_losses = {r["step"]: r["train_loss"] for r in split_metrics if "train_loss" in r}
    assert base_train_losses == split_train_losses
    for k in base_weights:
        assert torch.allclose(base_weights[k], split_weights[k], atol=1e-6, rtol=1e-6)
