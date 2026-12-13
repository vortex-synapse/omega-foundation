#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Automated Model Config & Compute Feasibility Verifier.
Reads every JSON in configs/models/, recomputes exact parameter counts from tensor dimensions,
asserts 100% equality with verified_total_params, and prints exact T4 x2 / TPU v5e-8 budgets.
Exits non-zero if any config drifts from mathematical truth.
"""
import json
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "configs" / "models"


def exact_params(cfg: dict) -> tuple[int, int]:
    v = cfg["vocab_size"]
    d = cfg["d_model"]
    L = cfg["n_layers"]
    nh = cfg["n_heads"]
    nkv = cfg["n_kv_heads"]
    dff = cfg["d_ff"]
    tied = cfg["tie_word_embeddings"]
    assert d % nh == 0 and nh % nkv == 0, f"Invalid head dims in {cfg['name']}"
    hd = d // nh
    emb = v * d
    lm = 0 if tied else emb
    attn = d * (nh * hd + 2 * nkv * hd + nh * hd) + 2 * hd  # GQA + QK-RMSNorm
    mlp = 3 * d * dff  # SwiGLU
    norms = 2 * d
    total = emb + lm + L * (attn + mlp + norms) + d
    return total, total - emb


def main() -> int:
    files = sorted(MODELS_DIR.glob("*.json"))
    if not files:
        print(f"ERROR: No model configs found in {MODELS_DIR}", file=sys.stderr)
        return 1

    print(f"Validating {len(files)} model configs in {MODELS_DIR}...\n")
    for fp in files:
        cfg = json.loads(fp.read_text(encoding="utf-8"))
        total, non_emb = exact_params(cfg)
        expected = cfg["verified_total_params"]
        if total != expected:
            print(f"FAIL {fp.name}: computed {total:,} != recorded {expected:,}", file=sys.stderr)
            return 1
        chin = 20 * total
        flops = 6 * total * chin
        t4_b, t4_c = flops / 52e12 / 3600, flops / 32.5e12 / 3600
        tpu_b, tpu_c = flops / 709.2e12 / 3600, flops / 472.8e12 / 3600
        emb_pct = 100.0 * (total - non_emb) / total
        print(
            f"PASS {cfg['name']:15s} | {total/1e6:7.2f}M total ({non_emb/1e6:7.2f}M non-emb, emb {emb_pct:4.1f}%) "
            f"| 20N={chin/1e9:5.2f}B | T4x2={t4_b:.2f}-{t4_c:.2f}h | TPUv5e-8={tpu_b:.2f}-{tpu_c:.2f}h"
        )
    print("\nALL MODEL CONFIGS MATHEMATICALLY VERIFIED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
