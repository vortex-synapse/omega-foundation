#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Phase 1 Licensed Streaming uint16 Shard Builder.
Streams a strictly licensed starter slice (FineWeb-Edu ODC-BY, Wikipedia-HI CC-BY-SA-4.0,
FineMath-4plus ODC-BY) with low disk/RAM footprint, writes a stratified UTF-8 corpus
sample, runs 32K vs 48K tokenizer ablation, encodes packed uint16 train.bin (95%) and
val.bin (5%) shards, and emits an SPDX provenance dataset_manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SOURCES = [
    {
        "id": "fineweb_edu",
        "dataset": "HuggingFaceFW/fineweb-edu",
        "subset": "sample-10BT",
        "split": "train",
        "text_field": "text",
        "license": "ODC-BY-1.0",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "weight": 0.55,
    },
    {
        "id": "wikipedia_hi",
        "dataset": "wikimedia/wikipedia",
        "subset": "20231101.hi",
        "split": "train",
        "text_field": "text",
        "license": "CC-BY-SA-4.0",
        "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "weight": 0.25,
    },
    {
        "id": "finemath_4plus",
        "dataset": "HuggingFaceTB/finemath",
        "subset": "finemath-4plus",
        "split": "train",
        "text_field": "text",
        "license": "ODC-BY-1.0",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/finemath",
        "weight": 0.20,
    },
]


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest without loading entire file into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stream_sources_to_corpus(
    corpus_path: Path, target_tokens: int, max_sample_bytes: int, tok_hi_upsample: int = 2
) -> tuple[list[str], dict[str, dict]]:
    """Stream documents from Hugging Face datasets and write stratified UTF-8 sample."""
    from datasets import load_dataset

    # Rough pre-BPE budget (~4.2 chars/token average across EN/HI/Math)
    total_char_budget = int(target_tokens * 4.5)
    corpus_path.parent.mkdir(parents=True, exist_ok=True)

    docs: list[str] = []
    source_stats: dict[str, dict] = {}
    sample_bytes = 0

    with corpus_path.open("w", encoding="utf-8") as cf:
        for src in SOURCES:
            char_budget = int(total_char_budget * src["weight"])
            chars_collected = 0
            doc_count = 0
            ds = load_dataset(
                src["dataset"],
                src["subset"],
                split=src["split"],
                streaming=True,
            )
            for row in ds:
                text = (row.get(src["text_field"]) or "").strip()
                if len(text) < 64:
                    continue
                docs.append(text)
                chars_collected += len(text)
                doc_count += 1
                if sample_bytes < max_sample_bytes:
                    line = text.replace("\n", " ") + "\n"
                    encoded = line.encode("utf-8")
                    repeats = tok_hi_upsample if src["id"] == "wikipedia_hi" else 1
                    for _ in range(repeats):
                        if sample_bytes >= max_sample_bytes:
                            break
                        cf.write(line)
                        sample_bytes += len(encoded)
                if chars_collected >= char_budget:
                    break

            source_stats[src["id"]] = {
                "dataset": src["dataset"],
                "subset": src["subset"],
                "license": src["license"],
                "url": src["url"],
                "docs": doc_count,
                "chars": chars_collected,
            }
            print(
                f"[stream] {src['id']}: docs={doc_count:,}, chars={chars_collected:,}, "
                f"license={src['license']}"
            )
    return docs, source_stats


def encode_uint16_shards(
    docs: list[str],
    tokenizer_path: Path,
    train_bin: Path,
    val_bin: Path,
    target_tokens: int,
    val_ratio: float = 0.05,
) -> dict[str, int]:
    """Encode documents into packed uint16 train.bin (95%) and val.bin (5%) shards."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    if tok.get_vocab_size() > 65535:
        raise ValueError(f"Vocab size {tok.get_vocab_size()} exceeds uint16 max (65535)")
    eos_id = tok.token_to_id("<|eos|>")
    if eos_id is None:
        eos_id = 0

    all_ids: list[int] = []
    for doc in docs:
        ids = tok.encode(doc).ids
        all_ids.extend(ids)
        all_ids.append(eos_id)
        if len(all_ids) >= target_tokens:
            break

    arr = np.asarray(all_ids[:target_tokens], dtype=np.uint16)
    split_idx = max(1, int(len(arr) * (1.0 - val_ratio)))
    train_arr = arr[:split_idx]
    val_arr = arr[split_idx:]

    train_arr.tofile(train_bin)
    val_arr.tofile(val_bin)
    return {
        "total_tokens": int(len(arr)),
        "train_tokens": int(len(train_arr)),
        "val_tokens": int(len(val_arr)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="OMEGA Phase 1 streaming uint16 shard builder")
    parser.add_argument("--target-tokens", type=int, default=15_000_000)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/phase1_data"))
    parser.add_argument("--tok-sample-mb", type=int, default=64)
    parser.add_argument(
        "--tok-hi-upsample",
        type=int,
        default=2,
        help="Upsample factor for Hindi Devanagari in tokenizer sample only (default: 2)",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = args.out_dir / "tok_sample" / "corpus.txt"
    tok_out_dir = args.out_dir / "tok_ablation"

    docs, source_stats = stream_sources_to_corpus(
        corpus_path=corpus_path,
        target_tokens=args.target_tokens,
        max_sample_bytes=args.tok_sample_mb * 1024 * 1024,
        tok_hi_upsample=max(1, args.tok_hi_upsample),
    )

    ablation_script = Path(__file__).resolve().parent / "phase1_tokenizer_ablation.py"
    subprocess.run(
        [
            sys.executable,
            str(ablation_script),
            "--vocab-sizes",
            "32768,49152",
            "--corpus",
            str(corpus_path),
            "--out-dir",
            str(tok_out_dir),
        ],
        check=True,
    )

    ablation_src = tok_out_dir / "ablation_summary.json"
    ablation_dst = args.out_dir / "tokenizer_ablation_report.json"
    ablation_dst.write_text(ablation_src.read_text(encoding="utf-8"), encoding="utf-8")

    tok_32k = tok_out_dir / "omega_tok_32768.json"
    train_bin = args.out_dir / "train.bin"
    val_bin = args.out_dir / "val.bin"
    token_counts = encode_uint16_shards(
        docs=docs,
        tokenizer_path=tok_32k,
        train_bin=train_bin,
        val_bin=val_bin,
        target_tokens=args.target_tokens,
    )

    manifest = {
        "phase": "Phase 1",
        "dtype": "uint16",
        "tokenizer": {
            "path": str(tok_32k),
            "vocab_size": 32768,
            "sha256": sha256_file(tok_32k),
        },
        "shards": {
            "train_bin": {
                "path": str(train_bin),
                "tokens": token_counts["train_tokens"],
                "sha256": sha256_file(train_bin),
            },
            "val_bin": {
                "path": str(val_bin),
                "tokens": token_counts["val_tokens"],
                "sha256": sha256_file(val_bin),
            },
        },
        "total_tokens": token_counts["total_tokens"],
        "tok_hi_upsample": max(1, args.tok_hi_upsample),
        "sources": source_stats,
    }
    manifest_path = args.out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
