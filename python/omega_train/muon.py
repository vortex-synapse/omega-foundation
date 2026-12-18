"""
OMEGA FOUNDATION — Muon + AdamW Hybrid Optimizer.
Applies 5-step Newton-Schulz orthogonalized momentum (Muon) with decoupled
weight decay and Moonlight RMS update scaling to 2D hidden Transformer matrices,
and standard AdamW to 1D norms, embeddings, and untied heads.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonalized update via 5-step quintic Newton-Schulz iteration."""
    if grad.ndim != 2:
        raise ValueError(f"Newton-Schulz requires 2D tensor, got shape {tuple(grad.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if (grad.is_cuda or grad.dtype == torch.bfloat16) else torch.float32
    x = grad.to(dtype=work_dtype)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(dtype=grad.dtype)


class HybridMuonAdamW(Optimizer):
    """Unified Optimizer dispatching Muon to 2D hidden weights and AdamW to 1D/embeddings."""

    def __init__(
        self,
        params: Iterable[dict],
        lr: float = 3e-3,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        defaults = dict(
            lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            kind="adamw",
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step across Muon and AdamW param groups."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            kind = group.get("kind", "adamw")
            wd = float(group["weight_decay"])
            if kind == "muon":
                lr = float(group["lr"])
                mom = float(group["momentum"])
                ns_steps = int(group["ns_steps"])
                nesterov = bool(group["nesterov"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.to(dtype=torch.float32)
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    elif state["momentum_buffer"].dtype != torch.float32:
                        state["momentum_buffer"] = state["momentum_buffer"].to(dtype=torch.float32)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    update_in = g.add(buf, alpha=mom) if nesterov else buf
                    ns_in = update_in.to(dtype=torch.bfloat16) if p.dtype == torch.bfloat16 else update_in
                    orth = zeropower_via_newtonschulz5(ns_in, steps=ns_steps)
                    rms_scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(dtype=p.dtype), alpha=-lr * rms_scale)
            else:
                lr = float(group.get("adamw_lr", group["lr"]))
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.to(dtype=torch.float32)
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    else:
                        if state["exp_avg"].dtype != torch.float32:
                            state["exp_avg"] = state["exp_avg"].to(dtype=torch.float32)
                        if state["exp_avg_sq"].dtype != torch.float32:
                            state["exp_avg_sq"] = state["exp_avg_sq"].to(dtype=torch.float32)
                    state["step"] += 1
                    step_t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bias_c1 = 1.0 - beta1**step_t
                    bias_c2 = 1.0 - beta2**step_t
                    step_size = lr / bias_c1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)
                    update = (exp_avg / denom) * step_size

                    if wd != 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update.to(dtype=p.dtype), alpha=-1.0)

        return loss

    def load_state_dict(self, state_dict: dict) -> None:
        """Load state dict while preserving FP32 optimizer state precision even on BF16 params."""
        super().load_state_dict(state_dict)
        saved_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        fp32_keys = ("momentum_buffer", "exp_avg", "exp_avg_sq")
        for saved_grp, grp in zip(saved_groups, self.param_groups):
            for saved_pid, p in zip(saved_grp.get("params", []), grp.get("params", [])):
                raw_st = saved_state.get(saved_pid)
                if not isinstance(raw_st, dict) or p not in self.state:
                    continue
                for key in fp32_keys:
                    if key in raw_st and isinstance(raw_st[key], torch.Tensor):
                        self.state[p][key] = raw_st[key].to(device=p.device, dtype=torch.float32, copy=True)


def build_muon_adamw(
    model: torch.nn.Module,
    muon_lr: float = 3e-3,
    adamw_lr: float = 3e-4,
    weight_decay: float = 0.1,
    momentum: float = 0.95,
    ns_steps: int = 5,
) -> HybridMuonAdamW:
    """Partition model parameters into Muon (2D hidden blocks) and AdamW (1D/embeddings)."""
    muon_params = []
    adamw_decay_params = []
    adamw_nodecay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_embed_or_head = ("embed_tokens" in name) or ("lm_head" in name)
        if param.ndim == 2 and not is_embed_or_head:
            muon_params.append(param)
        elif param.ndim >= 2:
            adamw_decay_params.append(param)
        else:
            adamw_nodecay_params.append(param)

    param_groups = []
    if muon_params:
        param_groups.append(
            {"params": muon_params, "kind": "muon", "lr": muon_lr, "weight_decay": weight_decay}
        )
    if adamw_decay_params:
        param_groups.append(
            {
                "params": adamw_decay_params,
                "kind": "adamw",
                "lr": adamw_lr,
                "adamw_lr": adamw_lr,
                "weight_decay": weight_decay,
            }
        )
    if adamw_nodecay_params:
        param_groups.append(
            {
                "params": adamw_nodecay_params,
                "kind": "adamw",
                "lr": adamw_lr,
                "adamw_lr": adamw_lr,
                "weight_decay": 0.0,
            }
        )

    return HybridMuonAdamW(
        param_groups,
        lr=muon_lr,
        adamw_lr=adamw_lr,
        momentum=momentum,
        ns_steps=ns_steps,
        weight_decay=weight_decay,
    )
