# 06 — Python Training Stack, Optimizer & Lifecycle Design

---

## 1. End-to-End 18-Stage Model Lifecycle

1. **Model Specification:** Single source of truth in `configs/models/omega_<size>.json`, verified by `scripts/verify_model_specs.py`.
2. **Architecture Implementation:** Clean, hackable PyTorch module (`omega_train/model.py`) + mirror JAX/Flax implementation (`omega_train/jax_model.py`) for TPU v5e-8.
3. **Parameter Initialization:** Truncated Normal ($\sigma=0.02$), depth-scaled residual projections ($\sigma / \sqrt{2L}$), RMSNorm weights = 1.0, zero biases.
4. **Tokenizer Design:** Byte-level BPE (`vocab_size=49,152`), NFKC normalization selectively applied (disabled on code), explicit chat/tool/thinking special tokens.
5. **Vocabulary Training:** Trained via Rust `tokenizers` on a stratified 2–5 GB sample (45% English Edu/Web, 25% Code, 20% Hindi Devanagari + Hinglish, 10% Math/Scientific).
6. **Training Data Preparation:** Pre-tokenized, packed fixed-length sequences (`uint16` since $49,152 < 65,535$—cuts disk & RAM bandwidth in half vs `int32`!) stored in memory-mapped `.bin` / Parquet shards with document-boundary attention masks.
7. **Objective:** Causal Next-Token Prediction with document-masking (no cross-document attention leakage).
8. **Loss Function:** Cross-Entropy with **z-loss regularization** ($10^{-4} \log^2 Z$) to prevent logit drift in FP16/BF16, computed via chunked/fused linear cross-entropy (`liger-kernel` on GPU when supported) to avoid materializing full `[B, S, V]` FP32 logit tensors.
9. **Optimizer Selection (Muon + AdamW Hybrid):**
   - **Hidden 2D Weight Matrices (`q,k,v,o_proj`, `gate,up,down_proj`):** **Muon** (Newton-Schulz 5-step orthogonalized momentum + decoupled weight decay = 0.1 + RMS update scaling per Moonshot AI's *Moonlight*, 2025). Delivers **~1.35x–2.0x compute efficiency** over AdamW AND uses **half the optimizer state memory** (1 momentum buffer instead of 2)! Apply Muon to `Q`, `K`, `V` separately rather than fused QKV.
   - **1D Parameters (RMSNorm) & Embeddings/LM-Head:** **AdamW** ($\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}, \text{wd}=0.1$).
   - **Fallback / Baseline:** Standard **AdamW** (or `bitsandbytes` 8-bit AdamW on memory-tight T4 runs) for ablation comparison.
10. **Learning-Rate Schedule:** **WSD (Warmup–Stable–Decay)** rather than rigid Cosine! Warmup (2–5% steps) → Stable plateau (allows indefinite continuation, checkpoint branching, and mid-training data-mix shifts without restarting!) → Fast linear/sqrt cooldown (last 10–15% tokens on highest-quality math/code/synthetic data).
11. **Mixed Precision:** **Native BF16 on TPU v5e-8** (no GradScaler needed); **FP16 + dynamic `torch.cuda.amp.GradScaler` on T4** (Turing `sm_75` has no hardware BF16 Tensor Cores; emulating BF16 on T4 is 3x–5x slower).
12. **Gradient Accumulation:** Target effective global batch size of **0.25M–0.5M tokens** (for 100M–350M) and **0.5M–1.0M tokens** (for 1B).
13. **Gradient Clipping:** Global L2 norm clip at `1.0`, logged every step to detect spikes early.
14. **Checkpoint Saving:** Atomic write to local NVMe/working dir (`safetensors` weights + sharded optimizer state + exact dataloader cursor + RNG states) → async `rclone copy` to `gdrive`.
15. **Training Recovery:** Automatic skip-batch & rollback to last verified checkpoint if loss spikes $>3\sigma$ above rolling mean or NaN occurs.
16. **Validation:** Held-out domain-stratified validation splits (English, Hindi, Hinglish, Code, Math) evaluated every 250–500M tokens.
17. **Generation:** Periodic qualitative sanity probes (10 fixed prompts across English/Hindi/Code/Math) logged to MLflow to catch repetition collapse early.
18. **Model Export:** Export weights to Hugging Face `safetensors` + `config.json` + `tokenizer.json`, then convert/quantize to GGUF (`Q8_0`, `Q4_K_M`) for `llama.cpp` and ISQ for `mistral.rs`.

## 2. Tokenizer Strategy (`omega-tok`)

| Dimension | Design Choice | Rationale |
|---|---|---|
| **Algorithm** | Byte-Level BPE (`tokenizers`) | Zero `<unk>` tokens on arbitrary UTF-8, code symbols, emojis, or mixed Devanagari/Latin text. |
| **Vocabulary Size** | **49,152** (≤1B) / **65,536** (≥3B) | Multiple of 128 for Tensor Cores; fits inside `uint16` (2 bytes/token); avoids bloated 151K embedding tables that waste >40% of parameters on a 350M model. |
| **Pre-Tokenization** | Regex splitting digits individually (1-digit chunks for math!), preserving indentation whitespace for Python/Rust, and isolating Devanagari script runs. | Prevents multi-digit arithmetic failures and preserves Python whitespace compression. |
| **Target Fertility** | English: ≤1.30 tok/word; Code: ≤1.45 tok/word; Hindi (Devanagari): ≤1.85 tok/word; Hinglish: ≤1.55 tok/word. | Standard English-centric tokenizers suffer 4–6 tok/word on Hindi; dedicated 20% Indic sampling cuts Hindi sequence cost by ~2.5x–3x. |
| **Special Tokens** | `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|im_start|>`, `<|im_end|>`, `<|think|>`, `<|/think|>`, `<|tool_call|>`, `<|/tool_call|>`, `<|tool_resp|>`, `<|/tool_resp|>` | Native support for ChatML, reasoning traces, and agentic tool calling from Stage 1. |
