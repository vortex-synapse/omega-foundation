# 10 — GPU & TPU Systems Engineering

---

## 1. Hardware Architecture Reality Check

| Specification | Kaggle GPU: NVIDIA Tesla T4 x2 | Kaggle TPU: Cloud TPU v5e-8 |
|---|---|---|
| **Architecture** | Turing (`sm_75`, 2018) | Google TPU v5e (2023/2026 default; replaced v3-8) |
| **Memory** | **2 × 16 GB GDDR6** (320 GB/s each; **NOT unified 32 GB**, PCIe Gen3 interconnect, no NVLink) | **8 × 16 GiB HBM = 128 GiB aggregate** (819 GB/s/chip; 400 GB/s bidirectional 2D-torus ICI) |
| **Peak Matrix Compute** | **65 TFLOPS FP16/card** (130 TFLOPS total) | **197 TFLOPS BF16/chip** (**1,576 TFLOPS total**) |
| **BF16 Support** | **NO native BF16** (must use FP16 + GradScaler) | **Native BF16** (no loss scaling needed) |
| **FlashAttention-2** | **NOT supported** (requires `sm_80+` Ampere) | **Pallas SplashAttention** (native fused attention) |
| **Host Machine** | 4 vCPU, 29 GB RAM, 20 GB `/kaggle/working` | Multi-core TPU host, high RAM, 20 GB `/kaggle/working` |
| **Max Session / Quota** | 12h/session, ~30h/week (P100 retired Sep 15, 2026) | 9h/session, ~20h/week (identity verification required; queue risk) |

## 2. Dual-Pipeline Strategy (Why One Script Cannot Rule Both)

Forcing PyTorch/CUDA code onto TPU v5e via naive PyTorch/XLA often suffers from graph recompilation stalls and poor MFU (<15%). Conversely, JAX/TPU code doesn't leverage `bitsandbytes`, `TRL`, or `lm-eval` as seamlessly on T4. Therefore, OMEGA maintains **two clean, weight-compatible pipelines sharing the exact same SafeTensors format and `config.json`**:

1. **TPU v5e-8 Pretraining Pipeline (`omega_train/tpu/`):**
   - **Recommended:** **JAX + Flax NNX + Optax + Pallas** (or Google's open-source **MaxText** patterns) with FSDP/SPMD sharding across the 8 TPU chips. Static shapes = zero XLA recompilation = 35–45% MFU!
   - **Alternative:** **PyTorch/XLA + FSDP** (only if team prefers 100% PyTorch; strictly enforce static padded sequence lengths and `xm.mark_step()` discipline).
2. **T4 x2 GPU Post-Training & Eval Pipeline (`omega_train/gpu/`):**
   - **PyTorch 2.x + NCCL + DDP / FSDP-2** (via `torchrun --nproc_per_node=2`).
   - **Attention:** `torch.nn.functional.scaled_dot_product_attention` (explicitly enables `math` / `mem_efficient` xFormers backend on `sm_75`).
   - **Memory Optimization:** Activation checkpointing (`torch.utils.checkpoint`, non-reentrant), `bitsandbytes` 8-bit AdamW / QLoRA for 1B–7B post-training, and `GradScaler` for FP16 stability.
   - **Skip DeepSpeed ZeRO-3 on T4x2** unless needed—PCIe Gen3 communication overhead between two T4s makes ZeRO-3 slower than PyTorch native FSDP-2 or DDP + 8-bit AdamW for ≤1B models.

## 3. Mandatory Pre-Training Hardware Benchmark Protocol

Before spending >2 hours of quota on any training run, run `scripts/bench_accelerator.py` and log all 10 metrics:
1. Effective tokens/sec (target: ≥17K tok/s on T4x2 or ≥245K tok/s on TPU v5e-8 for OMEGA-350M).
2. Steps/sec and Model FLOPs Utilization (MFU %).
3. Peak VRAM / HBM utilization (must leave ≥1.5 GiB headroom to avoid fragmentation OOMs).
4. Host RAM utilization (prevent Kaggle 29 GB OOM kills from dataloader workers).
5. Dataloader throughput (must exceed accelerator consumption by ≥2x; use memory-mapped `uint16` shards).
6. Checkpoint write time to `/kaggle/working` + `rclone` upload time to `gdrive`.
7. Cold-start checkpoint recovery time & exact loss continuity check (resumed loss must match pre-save loss within $10^{-4}$).
