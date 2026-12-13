# 05 — Rust-First Technology Selection & Ecosystem Audit

Rust is OMEGA's **primary systems, data-engineering, orchestration, and inference-serving language**—never used dogmatically where Python/JAX/PyTorch is objectively superior (distributed pretraining).

---

## 1. Machine Learning & Compute Frameworks Audit

| Crate | Repo / Status (2026) | License | CUDA / TPU | Production Maturity | Verdict |
|---|---|---|---|---|---|
| **Candle** (`huggingface/candle`) | Active (Hugging Face) | MIT / Apache-2.0 | CUDA (`cudarc`), Metal, CPU, WASM; **No TPU** | High (inference), Low (distributed training) | **ADOPT (Lightweight Inference / Reference Forward Pass)** |
| **Burn** (`tracel-ai/burn`, v0.22+) | Very Active | MIT / Apache-2.0 | CUDA/HIP/Metal/Vulkan via **CubeCL**; **No TPU** | Medium–High (single-node), Low (multi-node LLM pretrain) | **WATCH / RESEARCH** (Best pure-Rust training/inference unifier, but premature for Kaggle TPU/FSDP pretraining) |
| **CubeCL** (`tracel-ai/cubecl`) | Very Active | MIT / Apache-2.0 | CUDA, HIP, Metal, SPIR-V, WGSL | Medium | **WATCH** (Custom fused Rust GPU kernels for future OMEGA inference) |
| **tch-rs** | Maintenance | MIT / Apache-2.0 | libtorch C++ bindings | Medium (heavy C++ FFI) | **REJECT** (Worst of both worlds: C++ libtorch bloat without Python ecosystem) |
| **DFDX / Luminal / Numr** | Niche / Research | MIT / Apache-2.0 | Partial CUDA / experimental | Low | **REJECT** (Too immature/risky for core infrastructure) |

## 2. Inference & Serving Engines Audit

| Engine | Architecture | Quantization | Continuous Batching | License | Verdict |
|---|---|---|---|---|---|
| **mistral.rs** (`EricLBuehler/mistral.rs`) | Pure Rust (Candle-based) | ISQ (2–8 bit), GGUF, FP8, AWQ | Yes (PagedAttention, OpenAI API, MCP) | MIT | **PRIMARY RUST INFERENCE ENGINE** |
| **llama.cpp** (via `llama-cpp-2` Rust bindings) | C++ core + Rust wrapper | GGUF (Q2_K–Q8_0, IQ) | Yes | MIT | **PRIMARY CPU/EDGE FALLBACK & BENCHMARK BASELINE** |
| **tract** (`sonos/tract`) | Pure Rust ONNX/NNEF | INT8 | No (edge/embedded) | MIT / Apache-2.0 | **DEFER** (Only if targeting tiny ARM/edge IoT later) |

## 3. Data Factory, Core Systems & Agent Stack Audit

| Layer | Selected Primary Stack | Alternatives Audited | Justification |
|---|---|---|---|
| **Data Processing** | **Polars** + **Apache Arrow** + **Parquet** + **DataFusion** | Pandas, Spark | Zero-copy columnar memory, SIMD vectorized filtering, lazy out-of-core streaming on a laptop/single node (10x–25x faster than Python). |
| **Tokenization** | **Hugging Face `tokenizers`** (Rust crate) | SentencePiece (C++), `tiktoken-rs` | Native Rust BPE training & inference, zero-copy PyO3 bindings for Python training, exact parity between Rust serving and Python training. |
| **Async / HTTP API** | **Tokio** + **Axum** + **Tower** | Actix-web | Industry-standard Rust async ecosystem, composable middleware (auth, rate-limiting, OpenTelemetry tracing). |
| **Serialization & Storage** | **Serde** + **SQLx** (PostgreSQL / SQLite WAL) + **safetensors** | Diesel, JSONL | Compile-time checked SQL queries for experiment/provenance ledgers; zero-copy SafeTensors weight inspection. |
| **Observability** | **Tracing** + `tracing-opentelemetry` + `metrics-exporter-prometheus` | `log` / `env_logger` | Structured JSON logs + Prometheus/Grafana/OTel native export. |
| **Agent & MCP** | **`rust-mcp-sdk` (v2.x)** / **`rmcp`** | Custom JSON-RPC, `adk-rust` | Spec-compliant Rust MCP servers/clients (Stdio + Streamable HTTP) for safe, typed tool execution inside the Evolution Engine. |

## 4. Concrete Rust vs. Python Boundary

- **Rust (`crates/`):** `omega-data` (cleaning, dedup, PII filter, Parquet/Arrow sharding), `omega-tok` (tokenizer wrapper & fertility profiler), `omega-serve` (Axum API + `mistral.rs` runtime), `omega-orchestrator` (Kaggle/rclone checkpoint watcher, quota guard, MCP tool server).
- **Python (`python/omega_train/`):** Model training (PyTorch/JAX), Muon/AdamW optimization, TRL post-training, `lm-eval` / `Inspect AI` benchmarking.
- **Single-Stack Discipline:** We explicitly **do NOT** mix Burn + Candle + tch-rs simultaneously. We standardize on **Candle/`mistral.rs`** for Rust inference and **Polars/Arrow** for Rust data engineering.
