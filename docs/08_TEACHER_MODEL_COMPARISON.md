# 08 — Teacher Model Intelligence, License Audit & Adapter Architecture

**Critical Compliance Finding:** Not all "open-weight" models permit synthetic-data generation or distillation into an independent foundation model. Violating teacher terms taints OMEGA's entire commercial lineage.

---

## 1. Audited Open-Weight Teacher Families (Verified Late 2026)

| Teacher Family | Representative Revisions | Architecture & Context | License | Distillation / Synthetic Data Allowed? | Hardware / API Feasibility | Recommended OMEGA Role |
|---|---|---|---|---|---|---|
| **Qwen 3 / Qwen 3.5** | `Qwen3-32B`, `Qwen3-235B-A22B`, `Qwen3.5-27B/397B` | Dense & MoE, 32K–128K+, native thinking toggle | **Apache 2.0** | **YES (Unrestricted)** | 8B/14B/32B local/cloud; cheap API ($0.10–$0.60/M tok) | **PRIMARY GENERAL, MULTILINGUAL (HINDI) & TOOL-USE TEACHER** |
| **DeepSeek** | `DeepSeek-R1`, `DeepSeek-V3.2` | 671B MoE (37B active), MLA, 128K | **MIT** (R1 & V3.2 weights/code; check V3 base agreement nuances) | **YES (MIT permits distillation)** | API only for 671B; R1-Distill-Qwen-14B/32B local | **PRIMARY MATH & CHAIN-OF-THOUGHT REASONING TEACHER** |
| **NVIDIA Nemotron 3** | `Nemotron-3-Nano`, `Nemotron-3-Ultra` (550B/55B), `Nemotron-Labs-Teacher` | Hybrid Mamba-2 + MoE + Attention, up to 1M | **OpenMDW v1.1** | **YES (Explicitly released as distillation teachers!)** | Nano local/T4-quantized; Ultra via NIM/API | **PRIMARY AGENT, LONG-CONTEXT & VERIFIED REASONING TEACHER** |
| **OpenAI `gpt-oss`** | `gpt-oss-20b` (3.6B act), `gpt-oss-120b` (5.1B act) | Sparse MoE, 128K | **Apache 2.0** | **YES (Apache 2.0)** | `gpt-oss-20b` runs on single 16GB GPU (4-bit)! | **PRIMARY INSTRUCTION, SAFETY & STRUCTURED OUTPUT TEACHER** |
| **Mistral** | `Ministral-3-14B`, `Mistral-Small-3.2-24B`, `Mistral-Large-3` (675B/41B) | Dense & MoE, 128K | **Apache 2.0** (verify per model—some Mistral models use MRL!) | **YES (Apache 2.0 models only)** | 14B/24B quantized on single GPU / API | **SECONDARY CODE, EUROPEAN/MULTILINGUAL & DIVERSITY TEACHER** |
| **GLM (Zhipu)** | `GLM-4.5-Air`, `GLM-4.7`, `GLM-5` | MoE, 128K | **MIT** (GLM-4.5-Air / 4.7) | **YES (MIT)** | API / multi-GPU | **SECONDARY CODING & AGENT DIVERSITY TEACHER** |
| **Kimi (Moonshot)** | `Kimi-K2` (1T/32B), `Kimi-K2.5` | Fine-grained MoE (384 experts), MuonClip | **Modified MIT** (UI attribution only if >100M MAU & >$20M/mo rev) | **YES** (no distillation restriction) | API only | **SECONDARY AGENTIC CODING TEACHER** |
| **Gemma 3 / 3n** | `Gemma-3-27B`, `Gemma-3n` | Dense / MatFormer, 128K | **Gemma Terms of Use** (Non-OSI) | **PROHIBITED / HIGH RISK** (restricts training competing models & imposes derivative terms) | N/A | **EXCLUDE AS TEACHER** (Do not contaminate OMEGA training data with Gemma outputs!) |
| **Llama 3 / 4** | `Llama-3.3-70B`, `Llama-4-Maverick` | Dense / MoE | **Llama Community License** | **RESTRICTED** (700M MAU cap + "Built with Llama" / naming restrictions on derivatives) | N/A | **EXCLUDE AS TEACHER** (Avoid downstream licensing entanglement) |

## 2. Common Teacher-Adapter Interface (`omega-teacher`)

All teachers are accessed through a unified, provider-agnostic Rust/Python adapter trait:
- **Standardized Request:** `task_domain`, `prompt_template_id`, `system_prompt`, `enable_thinking: bool`, `json_schema: Option<Schema>`, `temperature`, `seed`.
- **Standardized Response & Provenance Envelope:** `teacher_model_id`, `teacher_revision_sha`, `license_spdx`, `raw_thinking_trace`, `final_answer`, `token_usage`, `latency_ms`, `timestamp_utc`.
- **Teacher Diversity Rule:** Never rely on a single teacher (prevents stylistic collapse and single-model blind spots), and **never assume majority voting equals truth**—majority voting among correlated LLMs frequently agrees on common misconceptions. Verification must be grounded in execution or retrieval (see Doc 09).

## 3. Top 5 Kaggle T4 x2–Runnable Teachers & Stable `llama-server` Recipe

On Kaggle T4 x2 (32 GB split VRAM, `sm_75`, no BF16/FP8/FlashAttention-2), sparse MoE models (~3B–3.6B active) run 3x–5x faster than dense 32B models:
1. **`Qwen3.5-35B-A3B` / `Qwen3-30B-A3B`** (Apache 2.0, ~19–22 GB `Q4_K_M`, 50/50 tensor-split) — Primary all-rounder (Hindi/Hinglish, general, tools).
2. **`openai/gpt-oss-20b`** (Apache 2.0, ~13–14 GB 4-bit) — Run **2x data-parallel** (1 instance per T4 GPU on ports 8001/8002) for 2x throughput on strict JSON/instructions/safety.
3. **`Qwen3-Coder-30B-A3B`** (Apache 2.0, ~19 GB `Q4_K_M`) — Primary Python/Rust coding teacher.
4. **`NVIDIA Nemotron-3-Nano-30B-A3B`** (OpenMDW/NVIDIA Open, ~18–20 GB) — Agentic & reasoning specialist.
5. **`DeepSeek-R1-Distill-Qwen-32B`** (MIT, ~19.8 GB) or **`Ministral-3-14B-Reasoning`** (Apache 2.0, ~9 GB) — Hard math & CoT specialist.

### Rock-Solid Dual-T4 Launch Command (`llama.cpp` CUDA `sm_75`)
```bash
./llama-server -m Qwen3-30B-A3B-Q4_K_M.gguf \
  --n-gpu-layers 99 --tensor-split 0.5,0.5 \
  --ctx-size 16384 --parallel 4 --cont-batching \
  --cache-type-k q8_0 --cache-type-v q8_0 --port 8000
```
