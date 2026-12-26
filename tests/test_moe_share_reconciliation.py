"""Synthetic unit tests for TAI-703 MOE share reconciliation analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from analysis import moe_share_reconciliation as mod
from taic_pipe.pii import PiiLeakError, scan_public_record_for_pii

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENCIES_PATH = REPO_ROOT / "analysis" / "moenv_agencies.json"


def _make_word_tokenizer_file(path: Path, vocab: dict[str, int]) -> Path:
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.save(str(path))
    return path


def _make_synthetic_resource(
    *,
    resource_key: str,
    file_sha256: str,
    content_sha256: str | None,
    snapshot_ids: list[str],
    in_catalog: bool = True,
    org_name: str | None = "環境部",
    license_category: str | None = "taic-sovereign-only",
    allow_public: bool | None = False,
    char_count: int = 100,
    official_token_count: int | None = 110,
    format_route: str = "plain_text",
    parse_status: str = "ok",
    chunk_count: int = 1,
    gemma3_raw: int = 80,
    gemma3_unwrapped: int = 80,
    qwen38_raw: int = 70,
    qwen38_unwrapped: int = 70,
    char_unwrapped: int = 100,
    stripped_wrapper_chars: int = 0,
) -> dict[str, Any]:
    return {
        "rid": f"00000-{resource_key}" if in_catalog else None,
        "resource_key": resource_key,
        "file_sha256": file_sha256,
        "content_sha256": content_sha256,
        "snapshot_ids": snapshot_ids,
        "in_catalog": in_catalog,
        "org_name": org_name,
        "license_category": license_category,
        "allow_public": allow_public,
        "char_count": char_count,
        "official_token_count": official_token_count,
        "format_route": format_route,
        "parse_status": parse_status,
        "chunk_count": chunk_count,
        "gemma3_raw": gemma3_raw,
        "gemma3_unwrapped": gemma3_unwrapped,
        "qwen38_raw": qwen38_raw,
        "qwen38_unwrapped": qwen38_unwrapped,
        "char_unwrapped": char_unwrapped,
        "stripped_wrapper_chars": stripped_wrapper_chars,
    }


def test_agency_mapping_file_valid_and_pii_clean() -> None:
    raw = json.loads(AGENCIES_PATH.read_text(encoding="utf-8"))
    scan_public_record_for_pii(raw)
    mapping = mod.load_agency_mapping(AGENCIES_PATH)
    assert mapping.hq_orgs == frozenset({"環境部"})
    assert mapping.affiliate_orgs == frozenset(
        {
            "環境部氣候變遷署",
            "環境部資源循環署",
            "環境部化學物質管理署",
            "環境部環境管理署",
            "國家環境研究院",
        }
    )
    assert mapping.all_moenv_orgs == mapping.hq_orgs | mapping.affiliate_orgs
    assert "臺北市政府環境保護局" in mapping.excluded_orgs
    assert "資源規劃司" in mapping.excluded_orgs
    assert "綜合規劃司" in mapping.excluded_orgs
    assert mapping.present_in_catalog == frozenset(
        {"環境部", "環境部化學物質管理署", "環境部氣候變遷署"}
    )


def test_load_agency_mapping_rejects_overlap(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "agencies": [
                    {
                        "org_name": "環境部",
                        "role": "headquarters",
                        "present_in_catalog": True,
                    }
                ],
                "excluded_agencies": [
                    {"org_name": "環境部", "gov_type": "CENTRAL", "reason": "conflict"}
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        mod.load_agency_mapping(bad)


def test_unwrap_ocr_chunk_variants() -> None:
    text, stripped = mod.unwrap_ocr_chunk("{text: alpha beta }", chunk_index=0, chunk_count=1)
    assert text == "alpha beta"
    assert stripped == len("{text: ") + len(" }")

    text, stripped = mod.unwrap_ocr_chunk("{text:alpha beta,}", chunk_index=0, chunk_count=1)
    assert text == "alpha beta"
    assert stripped == len("{text:") + len(",}")

    head, head_stripped = mod.unwrap_ocr_chunk("{text:first part", chunk_index=0, chunk_count=3)
    assert head == "first part"
    assert head_stripped == len("{text:")

    mid, mid_stripped = mod.unwrap_ocr_chunk("middle {text:kept}", chunk_index=1, chunk_count=3)
    assert mid == "middle {text:kept}"
    assert mid_stripped == 0

    tail, tail_stripped = mod.unwrap_ocr_chunk("last part ,}", chunk_index=2, chunk_count=3)
    assert tail == "last part"
    assert tail_stripped == len(" ,}")

    quoted, q_stripped = mod.unwrap_ocr_chunk("{'text': 'hello'}", chunk_index=0, chunk_count=1)
    assert quoted == "hello"
    assert q_stripped == len("{'text': '") + len("'}")


def test_tokenize_parquet_chunks_dedups_and_matches_naive_unwrap(tmp_path: Path) -> None:
    tok_a = _make_word_tokenizer_file(
        tmp_path / "tok_a.json",
        {"[UNK]": 0, "alpha": 1, "beta": 2, "gamma": 3, "delta": 4, "{text:": 5, "}": 6},
    )
    tok_b = _make_word_tokenizer_file(
        tmp_path / "tok_b.json",
        {"[UNK]": 0, "alpha": 1, "beta": 2, "gamma": 3, "delta": 4},
    )

    chunks_path = tmp_path / "chunks.parquet"
    rows = [
        # ocr_wrapped multi-chunk document (sha1)
        ("r1", "k1", "sha1", 0, "{text: alpha beta", 17, "ch1"),
        ("r1", "k1", "sha1", 1, "gamma delta", 11, "ch2"),
        ("r1", "k1", "sha1", 2, "alpha }", 7, "ch3"),
        # Duplicate row sharing sha1 (must NOT be double-counted!)
        ("r2", "k2", "sha1", 0, "{text: alpha beta", 17, "ch1"),
        ("r2", "k2", "sha1", 1, "gamma delta", 11, "ch2"),
        ("r2", "k2", "sha1", 2, "alpha }", 7, "ch3"),
        # plain_text doc (sha2)
        ("r3", "k3", "sha2", 0, "beta gamma", 10, "ch4"),
    ]
    table = pa.table(
        {
            "rid": [r[0] for r in rows],
            "resource_key": [r[1] for r in rows],
            "file_sha256": [r[2] for r in rows],
            "chunk_index": pa.array([r[3] for r in rows], type=pa.int32()),
            "text": [r[4] for r in rows],
            "char_count": pa.array([r[5] for r in rows], type=pa.int32()),
            "chunk_hash": [r[6] for r in rows],
        }
    )
    pq.write_table(table, chunks_path)

    file_meta = {
        "sha1": ("ocr_wrapped", 3),
        "sha2": ("plain_text", 1),
    }
    spec_a = mod.TokenizerSpec(key="gemma3", repo_id="synthetic/a", revision="rev-a", path=tok_a)
    spec_b = mod.TokenizerSpec(key="qwen38", repo_id="synthetic/b", revision="rev-b", path=tok_b)

    stats = mod.tokenize_parquet_chunks(
        chunks_path,
        file_meta=file_meta,
        tokenizer_a=spec_a,
        tokenizer_b=spec_b,
        batch_size=2,
    )

    assert set(stats) == {"sha1", "sha2"}
    s1 = stats["sha1"]
    assert s1.chunk_count_seen == 3
    assert s1.chunk_chars_raw == 17 + 11 + 7
    assert s1.stripped_wrapper_chars == len("{text: ") + len(" }")
    assert s1.chunk_chars_unwrapped == s1.chunk_chars_raw - s1.stripped_wrapper_chars
    # Whitespace pre-tokenizer splits punctuation, so "{text:" yields 3 tokens ("{", "text", ":").
    # Raw: 5 + 2 + 2 = 9; unwrapped: 2 + 2 + 1 = 5.
    assert s1.tok_a_raw == 9
    assert s1.tok_a_unwrapped == 5
    assert s1.tok_b_raw == 9
    assert s1.tok_b_unwrapped == 5

    s2 = stats["sha2"]
    assert s2.chunk_count_seen == 1
    assert s2.stripped_wrapper_chars == 0
    assert s2.tok_a_raw == 2
    assert s2.tok_a_unwrapped == 2
    assert s2.tok_b_raw == 2
    assert s2.tok_b_unwrapped == 2


def test_build_cross_tab_matrix_all_eight_combinations() -> None:
    mapping = mod.load_agency_mapping(AGENCIES_PATH)
    rows = [
        # MOE HQ, sovereign, unique content
        _make_synthetic_resource(
            resource_key="k1",
            file_sha256="s1",
            content_sha256="c1",
            snapshot_ids=["20261224"],
            org_name="環境部",
            license_category="taic-sovereign-only",
            char_count=100,
            official_token_count=120,
            gemma3_raw=80,
            gemma3_unwrapped=75,
            qwen38_raw=70,
            qwen38_unwrapped=65,
            char_unwrapped=92,
        ),
        # MOE HQ, sovereign, duplicate content shared with other agency!
        _make_synthetic_resource(
            resource_key="k2",
            file_sha256="s2",
            content_sha256="c_shared",
            snapshot_ids=["20261224"],
            org_name="環境部",
            license_category="taic-sovereign-only",
            char_count=50,
            official_token_count=60,
            gemma3_raw=40,
            gemma3_unwrapped=40,
            qwen38_raw=30,
            qwen38_unwrapped=30,
            char_unwrapped=50,
        ),
        # Other agency, sovereign, SAME content_sha256 as k2
        _make_synthetic_resource(
            resource_key="k3",
            file_sha256="s3",
            content_sha256="c_shared",
            snapshot_ids=["20261224"],
            org_name="文化部",
            license_category="taic-sovereign-only",
            char_count=50,
            official_token_count=60,
            gemma3_raw=40,
            gemma3_unwrapped=40,
            qwen38_raw=30,
            qwen38_unwrapped=30,
            char_unwrapped=50,
        ),
        # MOE affiliate, ogdl-1.0, unique content, NULL official token count
        _make_synthetic_resource(
            resource_key="k4",
            file_sha256="s4",
            content_sha256="c4",
            snapshot_ids=["20261224"],
            org_name="環境部化學物質管理署",
            license_category="ogdl-1.0",
            allow_public=True,
            char_count=40,
            official_token_count=None,
            gemma3_raw=30,
            gemma3_unwrapped=30,
            qwen38_raw=20,
            qwen38_unwrapped=20,
            char_unwrapped=40,
        ),
        # Non-MOE, ogdl-1.0, unique content
        _make_synthetic_resource(
            resource_key="k5",
            file_sha256="s5",
            content_sha256="c5",
            snapshot_ids=["20261224"],
            org_name="文化部",
            license_category="ogdl-1.0",
            allow_public=True,
            char_count=60,
            official_token_count=60,
            gemma3_raw=50,
            gemma3_unwrapped=50,
            qwen38_raw=50,
            qwen38_unwrapped=50,
            char_unwrapped=60,
        ),
    ]

    matrix = mod.build_cross_tab_matrix(rows, agency_mapping=mapping)
    assert len(matrix) == 8
    by_key = {(r["denominator"], r["moe_scope"], r["dedup"]): r for r in matrix}

    # all / hq_only / before_dedup: MOE=150/300 chars (0.5), off=180/300 (0.6)
    cell = by_key[("all", "hq_only", "before_dedup")]
    assert cell["file_count_total"] == 5
    assert cell["file_count_moe"] == 2
    assert cell["char_total"] == 300
    assert cell["char_moe"] == 150
    assert cell["char_share"] == pytest.approx(0.5)
    assert cell["official_total"] == 300
    assert cell["official_moe"] == 180
    assert cell["official_share"] == pytest.approx(0.6)
    assert cell["official_null_count"] == 1
    assert cell["gemma3_raw_share"] == pytest.approx(120 / 240, abs=1e-6)
    assert cell["gemma3_unwrapped_share"] == pytest.approx(115 / 235, abs=1e-6)
    assert cell["qwen38_unwrapped_share"] == pytest.approx(95 / 195, abs=1e-6)

    # all / hq_plus_affiliates / before_dedup: MOE=190/300 chars
    cell_aff = by_key[("all", "hq_plus_affiliates", "before_dedup")]
    assert cell_aff["char_moe"] == 190
    assert cell_aff["char_share"] == pytest.approx(190 / 300, abs=1e-6)

    # sovereign_only / hq_only / before_dedup: total=200 chars, MOE=150
    cell_sov = by_key[("sovereign_only", "hq_only", "before_dedup")]
    assert cell_sov["char_total"] == 200
    assert cell_sov["char_moe"] == 150
    assert cell_sov["char_share"] == pytest.approx(0.75)

    # sovereign_only / hq_only / after_content_dedup: c1 (100, moe) + c_shared (50, moe_any=True)
    cell_dedup = by_key[("sovereign_only", "hq_only", "after_content_dedup")]
    assert cell_dedup["char_total"] == 150
    assert cell_dedup["char_moe"] == 150
    assert cell_dedup["char_share"] == pytest.approx(1.0)
    assert cell_dedup["cross_org_dup_groups_with_moe"] == 1


def test_compute_official_ratio_diagnostics_and_gap_bridge() -> None:
    rows = [
        _make_synthetic_resource(
            resource_key="a",
            file_sha256="sa",
            content_sha256="ca",
            snapshot_ids=["20261224"],
            char_count=1000,
            official_token_count=1000,
            gemma3_raw=800,
            gemma3_unwrapped=800,
            qwen38_raw=700,
            qwen38_unwrapped=700,
            char_unwrapped=1000,
            format_route="plain_text",
        ),
        _make_synthetic_resource(
            resource_key="b",
            file_sha256="sb",
            content_sha256="cb",
            snapshot_ids=["20261224"],
            char_count=2000,
            official_token_count=2000,
            gemma3_raw=1600,
            gemma3_unwrapped=1600,
            qwen38_raw=1400,
            qwen38_unwrapped=1400,
            char_unwrapped=2000,
            format_route="plain_text",
        ),
        _make_synthetic_resource(
            resource_key="c",
            file_sha256="sc",
            content_sha256="cc",
            snapshot_ids=["20261224"],
            char_count=3000,
            official_token_count=3000,
            gemma3_raw=2400,
            gemma3_unwrapped=2400,
            qwen38_raw=2100,
            qwen38_unwrapped=2100,
            char_unwrapped=3000,
            format_route="plain_text",
        ),
        # Below min_chars threshold -> excluded
        _make_synthetic_resource(
            resource_key="tiny",
            file_sha256="st",
            content_sha256="ct",
            snapshot_ids=["20261224"],
            char_count=50,
            official_token_count=200,
            gemma3_raw=10,
            gemma3_unwrapped=10,
            qwen38_raw=10,
            qwen38_unwrapped=10,
            char_unwrapped=50,
            format_route="plain_text",
        ),
    ]
    diag = mod.compute_official_ratio_diagnostics(rows, min_chars=1000)
    plain = diag["by_format_route"]["plain_text"]
    assert plain["file_count"] == 3
    assert plain["official_over_gemma3_raw"]["weighted_ratio"] == pytest.approx(1.25)
    assert plain["official_over_gemma3_raw"]["p50"] == pytest.approx(1.25)
    assert math.isclose(plain["official_over_gemma3_raw"]["pearson_r"], 1.0, abs_tol=1e-9)
    assert plain["official_over_qwen38_raw"]["weighted_ratio"] == pytest.approx(
        1000 / 700, abs=1e-6
    )

    bridge = mod.build_gap_bridge(
        snap_1020={
            "file_count": 10,
            "char_total": 1000,
            "char_moe": 250,
            "official_total": 900,
            "official_moe": 270,
            "gemma3_raw_total": 700,
            "gemma3_raw_moe": 210,
            "qwen38_raw_total": 600,
            "qwen38_raw_moe": 180,
        },
        snap_1224={
            "file_count": 20,
            "char_total": 2000,
            "char_moe": 1000,
            "official_total": 2100,
            "official_moe": 1155,
            "gemma3_raw_total": 1500,
            "gemma3_raw_moe": 825,
            "qwen38_raw_total": 1300,
            "qwen38_raw_moe": 715,
        },
        catalog_datasets_total=2200,
        catalog_datasets_moe=1180,
        missing_from_1224_total=100,
        missing_from_1224_moe=25,
    )
    assert bridge["catalog_reconciliation_diff_total"] == 0
    assert bridge["catalog_reconciliation_diff_moe"] == 0
    assert bridge["snapshot_growth_delta_pp"]["char_share"] == pytest.approx(25.0)
    assert bridge["snapshot_growth_delta_pp"]["official_share"] == pytest.approx(25.0)
    assert bridge["unit_delta_1224_pp"]["official_minus_char"] == pytest.approx(5.0)
    assert bridge["moda_press_release"]["official_tokenizer_status"] == "官方口徑未知"


def test_render_markdown_and_pii_scan_fail_closed() -> None:
    payload: dict[str, Any] = {
        "official_tokenizer_status": "官方口徑未知",
        "as_of": "2026-12-26",
        "latest_snapshot_id": "20261224",
        "byte_identical_pairs": [
            {"from_snapshot_id": "20260824", "to_snapshot_id": "20260826", "member_count": 10}
        ],
        "tokenizers": {
            "gemma3": {
                "repo_id": "google/gemma-3-12b-it",
                "revision": "rev1",
                "vocab_size": 262145,
            },
            "qwen38": {"repo_id": "Qwen/Qwen3.8-27B", "revision": "rev2", "vocab_size": 248077},
        },
        "snapshots": [],
        "missing_from_1224": {
            "count": 0,
            "official_token_sum": 0,
            "by_queue_status": {},
            "by_license": {},
            "top_orgs": [],
        },
        "agency_mapping": {"agencies": [], "excluded_agencies": []},
        "cross_tab_20261224": [],
        "cross_tab_20261020": [],
        "ocr_wrapper_summary": {
            "ocr_wrapped_files_20261224": 0,
            "raw_chars": 0,
            "unwrapped_chars": 0,
            "stripped_wrapper_chars": 0,
            "gemma3_raw_tokens": 0,
            "gemma3_unwrapped_tokens": 0,
            "qwen38_raw_tokens": 0,
            "qwen38_unwrapped_tokens": 0,
        },
        "gap_bridge": {
            "snap_1020_char_share": 0.25,
            "snap_1020_official_share": 0.30,
            "snap_1224_char_share": 0.51,
            "snap_1224_official_share": 0.54,
            "catalog_official_total": 100,
            "catalog_official_moe": 54,
            "snap_1224_official_total": 90,
            "snap_1224_official_moe": 50,
            "missing_from_1224_total": 10,
            "missing_from_1224_moe": 4,
            "catalog_reconciliation_diff_total": 0,
            "catalog_reconciliation_diff_moe": 0,
            "snapshot_growth_delta_pp": {},
            "unit_delta_1224_pp": {},
            "moda_press_release": {
                "date": "2026-12-04",
                "url": "https://moda.gov.tw/press/press-releases/21730",
                "total_tokens_approx": 6_500_000_000,
                "moe_tokens_approx": 3_500_000_000,
                "derived_share_pct": 53.85,
                "context": "原文未寫百分比",
                "official_tokenizer_status": "官方口徑未知",
            },
        },
        "official_ratio_diagnostics": {"min_chars": 1000, "by_format_route": {}},
        "dedup_summary_20261224": {},
        "rerun_command": "uv run --extra analysis python -m analysis.moe_share_reconciliation",
    }
    md = mod.render_markdown_report(payload)
    assert "官方口徑未知" in md
    assert "20260824" in md and "20260826" in md
    assert "uv run --extra analysis python -m analysis.moe_share_reconciliation" in md
    scan_public_record_for_pii(md)

    with pytest.raises(PiiLeakError):
        scan_public_record_for_pii(md + "\nleak@example.com")
