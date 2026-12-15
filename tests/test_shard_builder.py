"""Unit tests for finite-source in-memory replay and quota redistribution."""
from __future__ import annotations

import sys
import types
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_phase2_v2_shards as builder  # noqa: E402


class _FakeEncoded:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _FakeTokenizer:
    def encode(self, text: str) -> _FakeEncoded:
        return _FakeEncoded([10 + (i % 100) for i in range(max(1, len(text.split())))])


def test_small_source_replays_without_reload_and_redistributes(tmp_path: Path, monkeypatch) -> None:
    load_calls: dict[str, int] = {}

    small_rows = [{"text": f"Small finite hinglish sample number {i} " * 8} for i in range(3)]
    large_rows = [{"text": f"Large streaming english educational document {i} " * 12} for i in range(120)]

    def fake_load_dataset(dataset, subset=None, data_dir=None, split="train", streaming=True):
        load_calls[dataset] = load_calls.get(dataset, 0) + 1
        return small_rows if dataset == "small/hinglish" else large_rows

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    sources = [
        {
            "id": "small_src",
            "dataset": "small/hinglish",
            "subset": None,
            "split": "train",
            "text_field": "text",
            "license": "MIT",
            "weight": 0.50,
        },
        {
            "id": "large_src",
            "dataset": "large/edu",
            "subset": None,
            "split": "train",
            "text_field": "text",
            "license": "ODC-BY-1.0",
            "weight": 0.50,
        },
    ]

    p_bin = tmp_path / "train.bin"
    v_bin = tmp_path / "val.bin"
    with p_bin.open("wb") as pf, v_bin.open("wb") as vf:
        res = builder.stream_phase_to_bins(
            sources=sources,
            target_tokens=3000,
            chunk_tokens=1500,
            tok=_FakeTokenizer(),
            eos_id=1,
            eval_ngrams=set(),
            seen_exact=set(),
            seen_near=set(),
            primary_f=pf,
            val_f=vf,
            val_ratio=0.1,
            seed_offset=42,
            max_epochs=3,
            small_source_max_docs=50_000,
        )

    assert load_calls == {"small/hinglish": 1, "large/edu": 1}
    assert res["sources"]["small_src"]["docs"] <= 3 * 3
    assert res["primary_tokens"] + res["val_tokens"] == 3000
    assert res["sources"]["large_src"]["docs"] > 0
