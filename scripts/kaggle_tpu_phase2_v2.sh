#!/usr/bin/env bash
# OMEGA FOUNDATION — Kaggle TPU VM v5e-8 Phase 2 v2 Launcher
# Pulls verified 2.0B uint16 shards + tokenizer to /tmp/omega_data/, validates
# SHA256SUMS and uint16 token ID bounds (< 49152), launches train_omega_tpu.py,
# and syncs final SafeTensors + logs to gdrive_models:omega-foundation/checkpoints/omega-100m-v2/.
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

echo "[tpu-launch] Pulling dataset shards & SHA256SUMS from ${DATASET_REMOTE}..."
for fname in train_stable.bin decay.bin val.bin SHA256SUMS; do
  rclone copy "${DATASET_REMOTE}/${fname}" "${DATA_DIR}" --transfers 4 --checksum --retries 5 --low-level-retries 10
done

if [[ ! -f "${DATA_DIR}/omega_tok_49152.json" ]]; then
  echo "[tpu-launch] Pulling omega_tok_49152.json from ${TOK_REMOTE}..."
  rclone copy "${TOK_REMOTE}" "${DATA_DIR}" --checksum --retries 5 --low-level-retries 10
fi

echo "[tpu-launch] Verifying SHA256SUMS..."
(cd "${DATA_DIR}" && sha256sum -c SHA256SUMS --ignore-missing)

echo "[tpu-launch] Verifying uint16 token bounds (< 49152)..."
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

echo "[tpu-launch] Launching OMEGA-100M TPU v5e-8 training..."
python3 scripts/train_omega_tpu.py \
  --config configs/models/omega-100m-48k.json \
  --train-config configs/training/phase2_100m_muon.yaml \
  --train-bin "${DATA_DIR}/train_stable.bin" \
  --decay-train-bin "${DATA_DIR}/decay.bin" \
  --val-bin "${DATA_DIR}/val.bin" \
  --out-dir "${OUT_DIR}" \
  --max-steps 15260 \
  --decay-start-step 12970 \
  --batch-size 8 \
  --grad-accum 1 \
  --rclone-dest "${CKPT_REMOTE}" \
  --resume auto \
  "$@"

echo "[tpu-launch] Syncing final SafeTensors, metrics.jsonl, and SHA256SUMS to ${CKPT_REMOTE}/..."
for artifact in omega-100m-scratch-v0.2.safetensors metrics.jsonl SHA256SUMS; do
  if [[ -f "${OUT_DIR}/${artifact}" ]]; then
    rclone copy "${OUT_DIR}/${artifact}" "${CKPT_REMOTE}/" --checksum --retries 5 --low-level-retries 10
  fi
done
echo "[tpu-launch] Done."
