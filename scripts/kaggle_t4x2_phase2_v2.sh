#!/usr/bin/env bash
# OMEGA FOUNDATION — Kaggle GPU T4 x2 Phase 2 v2 Launcher (14,998 Zero-Overread Steps)
# Pulls verified 2.0B uint16 shards + tokenizer to /tmp/omega_data/, verifies
# SHA256SUMS and uint16 token bounds (< 49152), restores the latest checkpoint from
# gdrive_models:omega-foundation/checkpoints/omega-100m-v2/ for seamless auto-resume,
# runs Dual-T4 DDP (2 * 4 * 8 * 2048 = 131,072 tok/step), and syncs checkpoints +
# final SafeTensors back to Drive.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

DATA_DIR="/tmp/omega_data"
OUT_DIR="/kaggle/working/run_omega_100m_v2"
DATASET_REMOTE="${OMEGA_DATASET_REMOTE:-gdrive_models:omega-foundation/datasets/phase2_v2_2b_48k}"
TOK_REMOTE="${OMEGA_TOK_REMOTE:-gdrive_models:omega-foundation/tokenizers/v2/omega_tok_49152.json}"
CKPT_REMOTE="${OMEGA_CKPT_REMOTE:-gdrive_models:omega-foundation/checkpoints/omega-100m-v2}"

mkdir -p "${DATA_DIR}" "${OUT_DIR}"

echo "[t4x2-launch] Pulling dataset shards & SHA256SUMS from ${DATASET_REMOTE}..."
for fname in train_stable.bin decay.bin val.bin SHA256SUMS; do
  rclone copy "${DATASET_REMOTE}/${fname}" "${DATA_DIR}" --transfers 4 --checksum --retries 5 --low-level-retries 10
done

if [[ ! -f "${DATA_DIR}/omega_tok_49152.json" ]]; then
  echo "[t4x2-launch] Pulling omega_tok_49152.json from ${TOK_REMOTE}..."
  rclone copy "${TOK_REMOTE}" "${DATA_DIR}" --checksum --retries 5 --low-level-retries 10
fi

echo "[t4x2-launch] Verifying SHA256SUMS..."
(cd "${DATA_DIR}" && sha256sum -c SHA256SUMS --ignore-missing)

echo "[t4x2-launch] Verifying uint16 token bounds (< 49152)..."
python3 - <<'PY'
import numpy as np
from pathlib import Path

for name in ("train_stable.bin", "decay.bin", "val.bin"):
    fp = Path("/tmp/omega_data") / name
    arr = np.memmap(fp, dtype=np.uint16, mode="r")
    max_id = int(arr.max())
    assert max_id < 49152, f"{name} has token id {max_id} >= 49152"
    print(f"PASS {name}: tokens={len(arr):,}, max_id={max_id}")
PY

echo "[t4x2-launch] Checking ${CKPT_REMOTE}/ for latest checkpoint to resume..."
LATEST_STEP_DIR="$(rclone lsf "${CKPT_REMOTE}/" --dirs-only 2>/dev/null | grep -E '^step_[0-9]+/?$' | sort | tail -n 1 | tr -d '/')" || true
if [[ -n "${LATEST_STEP_DIR}" ]]; then
  echo "[t4x2-launch] Pulling remote checkpoint ${LATEST_STEP_DIR} into ${OUT_DIR}/ for auto-resume..."
  rclone copy "${CKPT_REMOTE}/${LATEST_STEP_DIR}" "${OUT_DIR}/${LATEST_STEP_DIR}" --transfers 4 --checksum --retries 5 --low-level-retries 10
  rclone copy "${CKPT_REMOTE}/metrics.jsonl" "${OUT_DIR}/" --checksum --retries 5 --low-level-retries 10 || true
else
  echo "[t4x2-launch] No remote step_* checkpoint found; starting or using local checkpoints."
fi

echo "[t4x2-launch] Launching OMEGA-100M Dual-T4 DDP training (14,998 zero-overread steps)..."
torchrun --nproc_per_node=2 scripts/train_omega_100m.py \
  --config configs/models/omega-100m-48k.json \
  --train-config configs/training/phase2_100m_muon.yaml \
  --train-bin "${DATA_DIR}/train_stable.bin" \
  --decay-train-bin "${DATA_DIR}/decay.bin" \
  --val-bin "${DATA_DIR}/val.bin" \
  --out-dir "${OUT_DIR}" \
  --export-name omega-100m-scratch-v0.2.safetensors \
  --max-steps 14998 \
  --decay-start-step 12710 \
  --batch-size 4 \
  --grad-accum 8 \
  --eval-every 200 \
  --save-every 200 \
  --rclone-remote "${CKPT_REMOTE}" \
  --resume auto \
  "$@"

echo "[t4x2-launch] Syncing final SafeTensors, metrics.jsonl, and SHA256SUMS to ${CKPT_REMOTE}/..."
for artifact in omega-100m-scratch-v0.2.safetensors metrics.jsonl SHA256SUMS; do
  if [[ -f "${OUT_DIR}/${artifact}" ]]; then
    rclone copy "${OUT_DIR}/${artifact}" "${CKPT_REMOTE}/" --checksum --retries 5 --low-level-retries 10
  fi
done
echo "[t4x2-launch] Done."
