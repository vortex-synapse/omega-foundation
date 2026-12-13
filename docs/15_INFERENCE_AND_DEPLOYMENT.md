# 15 — Inference Runtime, Quantization & Production API

---

## 1. Inference Engine Comparison & Selection

| Engine | Language | Best Hardware | Continuous Batching | Quantization | Verdict |
|---|---|---|---|---|---|
| **`mistral.rs`** | Pure Rust (Candle) | Consumer GPU (CUDA/Metal) & CPU | Yes (PagedAttention) | ISQ (Q4–Q8), GGUF, FP8 | **PRIMARY RUST RUNTIME** (Single binary, OpenAI-compatible API, native Rust integration) |
| **`llama.cpp`** | C++ (+ Rust bindings) | CPU, Edge, Low-VRAM GPU | Yes (`llama-server`) | GGUF (Q4_K_M, Q8_0) | **PRIMARY EDGE/CPU RUNTIME & BENCHMARK BASELINE** |
| **`vLLM` / `SGLang`** | Python + CUDA/C++ | Multi-GPU Cloud Serving (A100/H100) | Industry-leading | FP8, AWQ, GPTQ | **FUTURE CLOUD SCALE** (Unnecessary overhead for ≤1B single-node serving; benchmark against `mistral.rs` before scaling) |
| **`Candle` (direct)** | Pure Rust | Embedded / WASM / Custom | Manual | GGUF / SafeTensors | **REFERENCE IMPLEMENTATION** (Verify exact numerical parity against PyTorch) |

## 2. Quantization & Speculative Decoding Strategy
- **Weight Format:** Canonical archive in **BF16/FP16 SafeTensors**; export **GGUF (`Q8_0` and `Q4_K_M`)** for edge deployment.
- **Small-Model Quantization Warning:** Models ≤350M degrade noticeably at 4-bit (`Q4_K_M`); default to **FP16 or Q8_0** for `OMEGA-100M/350M` (~200–700 MB RAM!), and reserve `Q4_K_M` for `OMEGA-1B` (~650 MB RAM) and `OMEGA-3B` (~1.9 GB RAM).
- **Native Speculative Decoding:** Because `OMEGA-10M` (8.65M) and `OMEGA-1B`/`3B` share the exact `omega-tok` vocabulary, `OMEGA-10M` can serve as a zero-overhead speculative draft model, boosting single-user decode speed by 1.8x–2.5x with mathematically identical output distribution.

## 3. Rust API Gateway (`crates/omega-serve`)
Built with **Tokio + Axum + Tower**:
- **Endpoints:** OpenAI-compatible `/v1/chat/completions` (SSE streaming), `/v1/completions`, `/v1/models`, `/healthz`, `/metrics`.
- **Production Controls:** Bearer/API-key auth (hashed in SQLite/PostgreSQL), token-bucket rate limiting (`tower_governor`), strict JSON request validation (`serde` + max token caps), structured `tracing` logs with request IDs, Prometheus histograms (TTFT, inter-token latency, active KV slots), and immutable `X-Omega-Model-Version` response headers.
