"""Unit tests for the Muon + AdamW hybrid optimizer."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

PYTHON_DIR = Path(__file__).resolve().parent.parent / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from omega_train.muon import build_muon_adamw, zeropower_via_newtonschulz5  # noqa: E402


class TinyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 16)
        self.q_proj = nn.Linear(16, 16, bias=False)
        self.down_proj = nn.Linear(16, 16, bias=False)
        self.norm = nn.Parameter(torch.ones(16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(x)
        h = torch.relu(self.q_proj(h))
        return self.down_proj(h) * self.norm


def test_newton_schulz_finite_and_bounded() -> None:
    torch.manual_seed(0)
    g = torch.randn(16, 32)
    out = zeropower_via_newtonschulz5(g, steps=5)
    assert out.shape == g.shape
    assert torch.isfinite(out).all()


def test_muon_adamw_parameter_partition_and_convergence() -> None:
    torch.manual_seed(42)
    model = TinyBlock()
    opt = build_muon_adamw(model, muon_lr=1e-2, adamw_lr=1e-2, weight_decay=0.1)

    kinds = {g["kind"]: len(g["params"]) for g in opt.param_groups}
    assert kinds.get("muon") == 2  # q_proj, down_proj
    assert kinds.get("adamw") >= 1  # embed_tokens + norm

    x = torch.randint(0, 32, (4, 8))
    target = torch.zeros(4, 8, 16)

    initial_loss = None
    final_loss = None
    for step in range(15):
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = torch.nn.functional.mse_loss(out, target)
        if step == 0:
            initial_loss = float(loss.item())
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
        assert torch.isfinite(loss).item()

    for p in model.parameters():
        assert torch.isfinite(p).all()
    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss * 0.5


def test_muon_adamw_bf16_uses_fp32_states_and_preserves_on_reload() -> None:
    torch.manual_seed(7)
    model = TinyBlock().to(dtype=torch.bfloat16)
    opt = build_muon_adamw(model, muon_lr=1e-2, adamw_lr=1e-2, weight_decay=0.1)

    x = torch.randint(0, 32, (2, 8))
    target = torch.zeros(2, 8, 16, dtype=torch.bfloat16)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x), target)
        loss.backward()
        opt.step()

    for p in model.parameters():
        assert p.dtype == torch.bfloat16

    for p, st in opt.state.items():
        if "momentum_buffer" in st:
            assert st["momentum_buffer"].dtype == torch.float32
        if "exp_avg" in st:
            assert st["exp_avg"].dtype == torch.float32
            assert st["exp_avg_sq"].dtype == torch.float32

    saved_sd = opt.state_dict()
    reloaded_model = TinyBlock().to(dtype=torch.bfloat16)
    reloaded_model.load_state_dict(model.state_dict())
    opt_reloaded = build_muon_adamw(reloaded_model, muon_lr=1e-2, adamw_lr=1e-2, weight_decay=0.1)
    opt_reloaded.load_state_dict(saved_sd)

    for p_orig, p_new in zip(model.parameters(), reloaded_model.parameters()):
        st_orig = opt.state[p_orig]
        st_new = opt_reloaded.state[p_new]
        for k in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
            if k in st_orig:
                assert st_new[k].dtype == torch.float32
                assert torch.equal(st_new[k], st_orig[k])
