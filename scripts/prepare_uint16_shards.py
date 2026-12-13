#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Phase 1 Licensed Streaming uint16 Shard Builder.
Streams a strictly licensed starter slice (FineWeb-Edu ODC-BY, Wikipedia-HI CC-BY-SA-4.0,
FineMath-4plus ODC-BY), builds a balanced 40% EN / 40% HI / 20% Math tokenizer sample
with an explicit >=25% Devanagari character assertion, runs 32K vs 48K BPE ablation,
deterministically shuffles all documents (seed=42) before 95/5 train.bin/val.bin
uint16 packing, and emits an SPDX provenance dataset_manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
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
        "tok_weight": 0.40,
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
        "tok_weight": 0.40,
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
        "tok_weight": 0.20,
    },
]


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest without loading entire file into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stream_sources(target_tokens: int) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """Stream documents per source without mixing or truncating downstream splits."""
    from datasets import load_dataset

    total_char_budget = int(target_tokens * 4.5)
    docs_by_src: dict[str, list[str]] = {}
    source_stats: dict[str, dict] = {}

    for src in SOURCES:
        char_budget = int(total_char_budget * src["weight"])
        chars_collected = 0
        src_docs: list[str] = []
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
            src_docs.append(text)
            chars_collected += len(text)
            if chars_collected >= char_budget:
                break

        docs_by_src[src["id"]] = src_docs
        source_stats[src["id"]] = {
            "dataset": src["dataset"],
            "subset": src["subset"],
            "license": src["license"],
            "url": src["url"],
            "docs": len(src_docs),
            "chars": chars_collected,
        }
        print(
            f"[stream] {src['id']}: docs={len(src_docs):,}, chars={chars_collected:,}, "
            f"license={src['license']}"
        )
    return docs_by_src, source_stats


def write_balanced_tokenizer_corpus(
    docs_by_src: dict[str, list[str]],
    corpus_path: Path,
    max_sample_chars: int = 40_000_000,
    tok_hi_upsample: int = 1,
) -> dict[str, float]:
    """Write a balanced 40% EN / 40% HI / 20% Math char-budget sample and assert >=25% Devanagari."""
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    total_chars = 0
    deva_chars = 0
    written_chars: dict[str, int] = {}

    with corpus_path.open("w", encoding="utf-8") as cf:
        for src in SOURCES:
            sid = src["id"]
            src_docs = docs_by_src[sid]
            if not src_docs:
                raise RuntimeError(f"No documents streamed for source {sid}")
            budget = int(max_sample_chars * src["tok_weight"])
            if sid == "wikipedia_hi" and tok_hi_upsample > 1:
                budget = max(budget, int(max_sample_chars * 0.40))
            used = 0
            idx = 0
            while used < budget:
                line = src_docs[idx % len(src_docs)].replace("\n", " ") + "\n"
                nchars = len(line)
                cf.write(line)
                used += nchars
                total_chars += nchars
                deva_chars += sum(1 for ch in line if "\u0900" <= ch <= "\u097f")
                idx += 1
                if idx > len(src_docs) * 20:
                    break
            written_chars[sid] = used

    deva_ratio = deva_chars / max(total_chars, 1)
    print(
        f"[tok_sample] chars={written_chars} | devanagari_char_share={deva_ratio:.3f} "
        f"({deva_chars:,}/{total_chars:,} chars)"
    )
    if deva_ratio < 0.25:
        raise AssertionError(
            f"Devanagari share {deva_ratio:.3f} < 0.25 in {corpus_path}; aborting BPE training."
        )
    return {
        "devanagari_char_share": round(deva_ratio, 4),
        **{f"chars_{k}": v for k, v in written_chars.items()},
    }


def encode_uint16_shards(
    docs: list[str],
    tokenizer_path: Path,
    train_bin: Path,
    val_bin: Path,
    target_tokens: int,
    val_ratio: float = 0.05,
) -> dict[str, int]:
    """Encode shuffled documents into packed uint16 train.bin (95%) and val.bin (5%)."""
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
    parser.add_argument("--vocab-size", type=int, default=32768, help="Target tokenizer vocab size (e.g., 32768 or 49152)")
    parser.add_argument("--tokenizer-path", type=Path, default=None, help="Optional pre-trained tokenizer JSON to reuse")
    parser.add_argument("--tok-sample-chars", type=int, default=40_000_000)
    parser.add_argument(
        "--tok-hi-upsample",
        type=int,
        default=2,
        help="Retained for CLI compatibility; tokenizer sample enforces 40%% HI char budget",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = args.out_dir / "tok_sample" / "corpus.txt"
    tok_out_dir = args.out_dir / "tok_ablation"

    docs_by_src, source_stats = stream_sources(target_tokens=args.target_tokens)
    tok_sample_stats: dict[str, float] = {}
    if args.tokenizer_path is not None:
        if not args.tokenizer_path.is_file():
            raise FileNotFoundError(f"Missing --tokenizer-path: {args.tokenizer_path}")
        selected_tok = args.tokenizer_path
    else:
        tok_sample_stats = write_balanced_tokenizer_corpus(
            docs_by_src=docs_by_src,
            corpus_path=corpus_path,
            max_sample_chars=args.tok_sample_chars,
            tok_hi_upsample=max(1, args.tok_hi_upsample),
        )
        vocab_list = sorted({32768, 49152, args.vocab_size})
        ablation_script = Path(__file__).resolve().parent / "phase1_tokenizer_ablation.py"
        subprocess.run(
            [
                sys.executable,
                str(ablation_script),
                "--vocab-sizes",
                ",".join(str(v) for v in vocab_list),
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
        selected_tok = tok_out_dir / f"omega_tok_{args.vocab_size}.json"

    # Deterministic shuffle across all multilingual sources BEFORE 95/5 split
    all_docs: list[str] = []
    for src in SOURCES:
        all_docs.extend(docs_by_src[src["id"]])
    random.Random(42).shuffle(all_docs)

    train_bin = args.out_dir / "train.bin"
    val_bin = args.out_dir / "val.bin"
    token_counts = encode_uint16_shards(
        docs=all_docs,
        tokenizer_path=selected_tok,
        train_bin=train_bin,
        val_bin=val_bin,
        target_tokens=args.target_tokens,
    )

    manifest = {
        "phase": "Phase 1",
        "dtype": "uint16",
        "shuffle_seed": 42,
        "tokenizer": {
            "path": str(selected_tok),
            "vocab_size": args.vocab_size,
            "sha256": sha256_file(selected_tok),
        },
        "tok_sample": tok_sample_stats,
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
        "sources": source_stats,
    }
    manifest_path = args.out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
