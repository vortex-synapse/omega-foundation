# Changelog

## [0.4.0] - 2026-12-15 (OMEGA-100M-v1 Completed & Phase 2 v2 2.0B Pipeline)
- Recorded `OMEGA-100M-v1` completion in `manifests/phase2_v1_report.json` (`3,600` steps, `~472M` tokens, `val_loss 4.5499 -> 3.0642`, `val_ppl 94.62 -> 21.42` in `8.30 hrs` on Dual-T4 DDP; SafeTensors `398,726,120` bytes verified on `gdrive_models:`).
- Added `scripts/eval_omega_baseline.py` for per-domain held-out perplexity (EN, HI non-Wiki, Hinglish, Math, Code) and zero-shot ARC-Easy, PIQA, and HellaSwag accuracy.
- Added `configs/data/phase2_v2_mix.yaml` (2.0B-token strictly permissive mix with 1.70B stable + 0.30B WSD decay phases) and `scripts/build_phase2_v2_shards.py` (streaming `/tmp/hf_cache`, dedup, 13-gram eval decontamination, `uint16` shards + `rclone` sync).
- Updated `scripts/train_omega_100m.py` with `--decay-train-bin` and `--decay-start-step` for WSD cooldown shard switching while preserving single-bin and `--resume auto` compatibility.

## [0.3.1] - 2026-12-13 (Phase 2 Ablations Passed & Large-Scale Pretrain Prep)
- Recorded verified Phase 2 ablations in `manifests/phase2_ablation_report.json`: Muon (`val_loss 4.1353`, `ppl 62.51` at step 150) achieved >1.5x efficiency over AdamW (`val_loss 4.5751`, `ppl 97.04`), and Unicode-aware `omega_tok_49152.json` reached `hi=1.000` fertility.
- Upgraded `scripts/prepare_uint16_shards.py` with bounded `--chunk-tokens` streaming disk-append encoding (RAM-safe for 500M–2B tokens) and `--rclone-dest` upload support.
- Hardened `scripts/train_omega_100m.py` TPU v5e-8 (`--device-type tpu`) path with XLA `bfloat16` autocast, CUDA-free scaler handling, and `xm.mark_step()` CPU checkpoint materialization.

## [0.3.0] - 2026-12-13 (Phase 1 Closed & Phase 2 OMEGA-100M Foundation)
- Closed Phase 1 (`run_omega_10m_v03` on 30M shuffled multilingual `uint16` tokens, commit `0f25972`: `train_loss 10.4111 -> 3.7969`, `val_loss 5.1877 -> 4.1227`, `val_ppl 179.06 -> 61.72`, `gdrive_models:` backup verified) and recorded `manifests/phase1_complete_report.json`.
- Upgraded `scripts/phase1_tokenizer_ablation.py` with Unicode script-aware `\p{Devanagari}+` regex splitting before Byte-Level BPE and `--verify-tokenizer` fertility check.
- Added `python/omega_train/muon.py` (5-step Newton-Schulz Muon + AdamW hybrid optimizer) and `tests/test_muon.py`.
- Added `scripts/train_omega_100m.py` (DDP + optional XLA/TPU + activation checkpointing + `--lr-schedule {cosine,wsd}` + `--resume` + `--rclone-dest` + SafeTensors export) and `configs/training/phase2_100m_muon.yaml`.

## [0.2.1] - 2026-12-12 (Expert Cross-Check & Audit Rebuild)
- Removed all stale v1 `OMEGA-Tiny` and `15 GB Drive` leftovers across docs 02–20.
- Unified `docs/03_FEASIBILITY_AND_COMPUTE_ANALYSIS.md` into a single verified model table (`OMEGA-10M` → `OMEGA-3B`).
- Upgraded `scripts/verify_model_specs.py` to load and assert exact parameter counts directly against `configs/models/*.json`.
- Added starter `configs/training/t4_ddp_10m.yaml` and `configs/guard/policy_v1.yaml`.
- Removed `<your-org>` placeholder from `Cargo.toml` and verified zero broken links or placeholders.

## [0.2.0] - 2026-12-12 (Hybrid Master Plan)
- Merged OMEGA FOUNDATION + OMEGA INTELLIGENCE (Anti-Hallucination, 7-Category Memory, Reasoning) + OMEGA JARVIS (10 Agents + OMEGA GUARD).
- Added verified `OMEGA-10M` (32K) and `OMEGA-100M` (32K vs 48K) configs and executable verifier.
- Added Mamba-3 (ICLR 2026) architecture audit, Top 5 Kaggle T4 x2 teacher ensemble + `llama-server` dual-T4 recipe, and exact hardware topology (N3540, Redmi 12 5G, Oracle Cloud, Cloudflare, 2 TB Google Drive).
- Added `DECISIONS.md` and `CHANGELOG.md`.
