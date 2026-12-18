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


def test_dolmino_cc_by_sa_and_nonpermissive_filter() -> None:
    blocked_rows = [
        {"source": "dolma_v1_7_wikipedia", "text": "clean prose"},
        {"source": "enwiki", "text": "clean prose"},
        {"source": "stackexchange", "text": "q&a text"},
        {"source": "flan", "license": "CC-BY-SA-4.0", "text": "qa"},
        {"source": "code", "license": "GPL-3.0", "text": "fn main()"},
        {"source": "web", "license": "CC-BY-NC-4.0", "text": "blocked nc"},
        {"source": "web", "license": "NC", "text": "blocked standalone nc"},
        {"metadata": {"source": "proprietary_books", "license": "Proprietary"}, "text": "book"},
    ]
    for row in blocked_rows:
        assert builder.is_dolmino_row_permissive(row) is False, f"Expected blocked: {row}"

    allowed_rows = [
        {"source": "dclm-baseline", "license": "CC-BY-4.0", "text": "high quality prose"},
        {"source": "dolmino_math_science", "license": "ODC-BY-1.0", "text": "science text should not match nc"},
        {"source": "pes2o", "text": "paper abstract"},
        {"source": "flan", "metadata": {"license": "Apache-2.0"}, "text": "wiki inside text only is ok"},
    ]
    for row in allowed_rows:
        assert builder.is_dolmino_row_permissive(row) is True, f"Expected allowed: {row}"


def test_only_phase_decay_preserves_stable_and_updates_manifest_sums(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    import json

    out_dir = tmp_path / "shards"
    out_dir.mkdir()
    stable_bin = out_dir / "train_stable.bin"
    val_bin = out_dir / "val.bin"
    stable_bin.write_bytes(b"STABLE_KEEP_1234")
    val_bin.write_bytes(b"VAL_KEEP_5678")
    stable_sha = hashlib.sha256(b"STABLE_KEEP_1234").hexdigest()
    val_sha = hashlib.sha256(b"VAL_KEEP_5678").hexdigest()
    (out_dir / "SHA256SUMS").write_text(f"{stable_sha}  train_stable.bin\n{val_sha}  val.bin\n", encoding="utf-8")
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "shards": {"train_stable_bin": {"tokens": 999, "sha256": stable_sha}, "val_bin": {"tokens": 10, "sha256": val_sha}},
                "stable_phase": {"primary_tokens": 999, "val_tokens": 10},
            }
        ),
        encoding="utf-8",
    )

    mix_yaml = tmp_path / "mix.yaml"
    mix_yaml.write_text(
        "\n".join(
            [
                "license_policy:",
                "  allowed_licenses: [ODC-BY-1.0, MIT]",
                "  blocked_terms: [CC-BY-NC]",
                "stable_phase:",
                "  target_tokens: 100",
                "  sources: []",
                "decay_phase:",
                "  target_tokens: 120",
                "  sources:",
                "    - id: dolmino_mix",
                "      dataset: allenai/dolmino-mix-1124",
                "      subset: null",
                "      split: train",
                "      text_field: text",
                "      license: ODC-BY-1.0",
                "      filter_permissive_dolmino: true",
                "      weight: 1.0",
            ]
        ),
        encoding="utf-8",
    )

    tok_path = tmp_path / "tok.json"
    tok_path.write_text("{}", encoding="utf-8")

    class _FakeTok(_FakeTokenizer):
        def get_vocab_size(self) -> int:
            return 49152

        def token_to_id(self, sym: str):
            return 0

    fake_tok_mod = types.ModuleType("tokenizers")
    fake_tok_mod.Tokenizer = types.SimpleNamespace(from_file=lambda p: _FakeTok())
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tok_mod)

    rows = [
        {"source": "wikipedia", "text": "Wikipedia cc-by-sa row that must be skipped cleanly " * 4},
        {"source": "dclm", "text": "Permissive high quality educational math document alpha " * 8},
        {"source": "pes2o", "text": "Permissive scientific reasoning paper abstract beta " * 8},
        {"source": "flan", "text": "Permissive instruction following reasoning example gamma " * 8},
    ]
    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = lambda *a, **kw: list(rows)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)
    monkeypatch.setattr(builder, "build_eval_13gram_index", lambda: set())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_phase2_v2_shards.py",
            "--mix-config",
            str(mix_yaml),
            "--tokenizer-path",
            str(tok_path),
            "--out-dir",
            str(out_dir),
            "--only-phase",
            "decay",
            "--decay-tokens",
            "60",
            "--chunk-tokens",
            "60",
            "--skip-sync",
        ],
    )

    assert builder.main() == 0
    assert stable_bin.read_bytes() == b"STABLE_KEEP_1234"
    assert val_bin.read_bytes() == b"VAL_KEEP_5678"
    assert (out_dir / "decay.bin").is_file()
    manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["shards"]["train_stable_bin"]["sha256"] == stable_sha
    assert manifest["shards"]["decay_bin"]["tokens"] == 60
    assert manifest["decay_phase"]["license_skips"] >= 1
    sums_text = (out_dir / "SHA256SUMS").read_text(encoding="utf-8")
    assert "train_stable.bin" in sums_text
    assert "val.bin" in sums_text
    assert "decay.bin" in sums_text
