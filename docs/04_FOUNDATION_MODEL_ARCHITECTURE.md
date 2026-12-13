# 04 — Foundation Model Architecture Research & Selection

---

## 1. Transformer Component Audit (Part 4.1)

| Component | Technical Role | Decision for OMEGA v1 | Engineering Rationale |
|---|---|---|---|
| **Decoder-Only Transformer** | Autoregressive next-token prediction | **ADOPT** | Highest scaling predictability, best hardware utilization on both T4 and TPU v5e-8. |
| **Grouped Query Attention (GQA)** | Shares K/V heads across Q head groups (4:1 / 5:1 ratio) | **ADOPT** | Cuts KV-cache memory & bandwidth by 4x–5x vs MHA with negligible quality loss; avoids MQA's training instability. |
| **Multi-Head / Multi-Query Attention** | 1:1 (MHA) or N:1 (MQA) Q-to-KV ratio | **REJECT** | MHA bloats KV cache; MQA degrades reasoning quality on small models. |
| **Sliding Window Attention (SWA)** | Local windowed attention (Mistral-style) | **DEFER (v2)** | Unnecessary at 2K–4K context; revisit for 32K–128K long-context hybrids (e.g., 3:1 SWA-to-Full layers like Gemma 3). |
| **RoPE (Rotary Position Embeddings)** | Relative positional encoding via complex rotation | **ADOPT** | Standard across Llama/Qwen/Mistral; clean context extension via ABF ($\theta$: 10,000 → 1,000,000) + YaRN. |
| **Pre-RMSNorm + QK-RMSNorm** | Stabilizes residual stream & attention logits | **ADOPT** | RMSNorm removes mean-centering overhead (faster than LayerNorm); Qwen3-style QK-Norm prevents FP16 attention logit explosion on T4 GPUs. |
| **SwiGLU MLP** | Gated activation ($(\text{SiLU}(xW_g) \odot xW_u)W_d$) | **ADOPT** | Consistently outperforms GELU/ReLU per FLOP; set $d_{ff} \approx \frac{8}{3} d_{model}$ rounded to multiple of 128/256. |
| **FlashAttention / SDPA** | IO-aware fused attention | **CONDITIONAL** | **CRITICAL:** FlashAttention-2 requires Ampere (`sm_80+`) and **does NOT run on Turing T4 (`sm_75`)**. Use PyTorch `F.scaled_dot_product_attention` (auto-routes to memory-efficient/xFormers on T4, FlashAttention on A100/H100, and Pallas SplashAttention on TPU v5e). |
| **KV Cache + Speculative Decoding** | Inference acceleration | **ADOPT (Serving)** | Paged KV-cache in inference; `OMEGA-10M` (8.65M, 32K) validates the speculative serving pipeline—for zero-mismatch speculative decoding against `OMEGA-1B` (49,152 vocab), pair a matching 49,152-vocab draft model. |

## 2. Alternative Architectures Audit (Part 4.2 & 4.3)

| Architecture | Param Efficiency | Train Throughput | Inference Memory | Long Context | T4 / TPU Compatibility | Rust Feasibility | Ecosystem Maturity | Verdict |
|---|---|---|---|---|---|---|---|---|
| **Dense GQA Transformer (Llama/Qwen3-style)** | High | Excellent | $O(L)$ KV cache | Good (YaRN) | **100% Native** | **100% (Candle/mistral.rs)** | **Gold Standard** | **PRIMARY v1** |
| **Fine-Grained MoE (DeepSeek/Qwen3-MoE)** | Very High (>7B) | Complex (all-to-all) | High VRAM (all experts) | Good | Poor on T4x2 (PCIe bottleneck); Good on TPU | Medium | High | **FUTURE ALT #1 (≥7B)** |
| **Hybrid Mamba-2 + Attention (Nemotron-3/Jamba)** | High | Good on A100/H100 | **Constant $O(1)$** for SSM layers | **Excellent (1M+)** | Poor on T4 (`mamba-ssm` Triton kernels struggle on sm_75) & tricky on TPU XLA | Low–Medium | Growing | **FUTURE ALT #2 (Long-Context)** |
| **Pure Mamba / SSM** | Medium–High | Good | Constant $O(1)$ | Excellent | Custom CUDA kernels needed | Low | Medium | **REJECT for v1** (weaker in-context recall/copying than Attention) |
| **RWKV-7 / RetNet / Linear Attention** | Medium | Good | Constant $O(1)$ | Excellent | Custom WKV CUDA kernels | Medium | Niche | **REJECT for v1** (smaller tooling/eval/distillation ecosystem) |

## 3. Recommended Architecture Selection

### Primary Initial Architecture: `OMEGA-Dense-v1`
A clean, hardware-friendly **Qwen3/Llama-3 hybrid decoder-only Transformer**:
- **Normalization:** Pre-RMSNorm (`eps=1e-6`) + QK-RMSNorm inside attention.
- **Attention:** Bias-free GQA (3:1 to 5:1 ratio), RoPE (`theta=10000` for 2K–4K pretrain, `theta=500000+` for long-context CPT).
- **FFN:** Bias-free SwiGLU with hidden dimension rounded to multiples of 64/128 for Tensor Core / TPU MXU alignment.
- **Embeddings:** Tied input/output embeddings for ≤1B models (saves 6.3M–100.7M parameters), untied for ≥3B.
- **Initialization:** Normal($\mu=0, \sigma=0.02$), with residual output projections (`o_proj`, `down_proj`) scaled by $1 / \sqrt{2 \cdot n_{layers}}$ to stabilize deep networks from step 0.

### Two Future Research Alternatives (Post-1B Validation)
1. **Future Alternative 1 — `OMEGA-MoE` (Fine-Grained MoE with Shared Expert + Aux-Loss-Free Balancing):** Once compute moves to multi-GPU/TPU pods, scale total capacity (e.g., 8B–16B total / 1.5B–2B active) using Moonlight/DeepSeek-V3 style routing and Muon optimization.
2. **Future Alternative 2 — `OMEGA-Hybrid` (Mamba-2 + GQA Attention Hybrid):** Following NVIDIA Nemotron-3 Ultra/Nano (2026), interleave ~75% Mamba-2 SSM layers with ~25% GQA attention layers to unlock 128K–1M context with tiny KV cache on consumer hardware.

## 4. Mamba-3 (ICLR 2026) & Multimodal (`OMEGA-MM`) Research Addendum
- **Mamba-3 (Lahoti, Dao, Gu et al., ICLR 2026 Oral, `arXiv:2603.15569`):** Introduces exponential-trapezoidal discretization, complex-valued state updates (data-dependent RoPE solving state-tracking/arithmetic tasks where Mamba-2 fails), and MIMO formulation (up to 4x decode FLOP efficiency at fixed latency). Kept as a **Phase 5 research track** because T4 (`sm_75`) & TPU XLA lack mature production Mamba-3 kernels.
- **`OMEGA-MM` (Phase 5):** Progressive multimodal expansion (Vision Transformer + OCR/Charts → Audio STT/TTS → Temporal Video) aligned without degrading core text capabilities.
