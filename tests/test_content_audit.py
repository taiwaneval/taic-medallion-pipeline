"""Offline synthetic unit tests for analysis.content_audit (TAI-732)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from analysis.content_audit import (
    CALIBRATION_LABEL_CODES,
    CHUNKS_SCHEMA_COLS,
    LocalPathLeakError,
    analyze_chunk_text,
    apply_human_review,
    assert_no_local_paths,
    parse_release_year,
    quantiles,
    run_audit,
    wilson_interval,
    year_band,
)
from taic_pipe.bronze.local_ingest import CHUNKS_SCHEMA, RESOURCES_SCHEMA, LocalOnlyError
from taic_pipe.pii import PiiLeakError


def _write_synthetic_workspace(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path]:
    """Create minimal synthetic DuckDB/Parquet + catalog + private dirs."""
    db_root = tmp_path / "duckdb"
    catalog_dir = tmp_path / "catalog"
    out_dir = tmp_path / "outputs"
    private_dir = tmp_path / "private"
    db_root.mkdir(parents=True)
    catalog_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    private_dir.mkdir(parents=True)

    # 6 synthetic files in snapshot 20261224 + 1 old-snapshot-only file (must be excluded)
    resources_rows: list[dict[str, Any]] = [
        # 1. ocr_wrapped (MOE, JSON, restricted, null newline, ABAB, U+FFFD, PUA)
        {
            "rid": "taic__00-0000-0000-0000-000000000001",
            "resource_key": "00-0000-0000-0000-000000000001",
            "file_sha256": "a" * 64,
            "content_sha256": "1" * 64,
            "file_size_bytes": 1000,
            "snapshot_ids": ["20261224"],
            "first_snapshot_id": "20261224",
            "last_snapshot_id": "20261224",
            "snapshot_count": 1,
            "is_latest_version": True,
            "in_catalog": True,
            "pid": "pid-ocr-1",
            "org_name": "環境部",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "char_count": 0,  # filled after building chunks
            "chunk_count": 2,
            "official_token_count": 500,
            "hash": "f" * 40,
            "format_route": "ocr_wrapped",
            "parse_status": "ok",
            "error_reason": None,
            "parser_mode": "json_loads",
            "source_zip": "taic-20261224.zip",
        },
        # 2. ocr_wrapped missing official_token_count
        {
            "rid": "taic__00-0000-0000-0000-000000000002",
            "resource_key": "00-0000-0000-0000-000000000002",
            "file_sha256": "b" * 64,
            "content_sha256": "2" * 64,
            "file_size_bytes": 500,
            "snapshot_ids": ["20261224"],
            "first_snapshot_id": "20261224",
            "last_snapshot_id": "20261224",
            "snapshot_count": 1,
            "is_latest_version": True,
            "in_catalog": True,
            "pid": "pid-ocr-2",
            "org_name": "環境部",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "char_count": 0,
            "chunk_count": 1,
            "official_token_count": None,
            "hash": "e" * 40,
            "format_route": "ocr_wrapped",
            "parse_status": "ok",
            "error_reason": None,
            "parser_mode": "json_loads",
            "source_zip": "taic-20261224.zip",
        },
        # 3. plain_text open control (with newlines, 1 ABAB hit in body)
        {
            "rid": "taic__00-0000-0000-0000-000000000003",
            "resource_key": "00-0000-0000-0000-000000000003",
            "file_sha256": "c" * 64,
            "content_sha256": "3" * 64,
            "file_size_bytes": 800,
            "snapshot_ids": ["20261224"],
            "first_snapshot_id": "20261224",
            "last_snapshot_id": "20261224",
            "snapshot_count": 1,
            "is_latest_version": True,
            "in_catalog": True,
            "pid": "pid-plain-open",
            "org_name": "農業部",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "char_count": 0,
            "chunk_count": 2,
            "official_token_count": 300,
            "hash": "d" * 40,
            "format_route": "plain_text",
            "parse_status": "ok",
            "error_reason": None,
            "parser_mode": "json_loads",
            "source_zip": "taic-20261224.zip",
        },
        # 4. plain_text restricted
        {
            "rid": "taic__00-0000-0000-0000-000000000004",
            "resource_key": "00-0000-0000-0000-000000000004",
            "file_sha256": "d" * 64,
            "content_sha256": "4" * 64,
            "file_size_bytes": 400,
            "snapshot_ids": ["20261224"],
            "first_snapshot_id": "20261224",
            "last_snapshot_id": "20261224",
            "snapshot_count": 1,
            "is_latest_version": True,
            "in_catalog": True,
            "pid": "pid-plain-res",
            "org_name": "交通部",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "char_count": 0,
            "chunk_count": 1,
            "official_token_count": 120,
            "hash": "c" * 40,
            "format_route": "plain_text",
            "parse_status": "ok",
            "error_reason": None,
            "parser_mode": "json_loads",
            "source_zip": "taic-20261224.zip",
        },
        # 5. pseudo_json
        {
            "rid": "taic__00-0000-0000-0000-000000000005",
            "resource_key": "00-0000-0000-0000-000000000005",
            "file_sha256": "e" * 64,
            "content_sha256": "5" * 64,
            "file_size_bytes": 300,
            "snapshot_ids": ["20261224"],
            "first_snapshot_id": "20261224",
            "last_snapshot_id": "20261224",
            "snapshot_count": 1,
            "is_latest_version": True,
            "in_catalog": True,
            "pid": "pid-pseudo",
            "org_name": "文化部",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "char_count": 0,
            "chunk_count": 1,
            "official_token_count": 80,
            "hash": "b" * 40,
            "format_route": "pseudo_json",
            "parse_status": "ok",
            "error_reason": None,
            "parser_mode": "json_loads",
            "source_zip": "taic-20261224.zip",
        },
        # 6. csv_table
        {
            "rid": "taic__00-0000-0000-0000-000000000006",
            "resource_key": "00-0000-0000-0000-000000000006",
            "file_sha256": "f" * 64,
            "content_sha256": "6" * 64,
            "file_size_bytes": 250,
            "snapshot_ids": ["20261224"],
            "first_snapshot_id": "20261224",
            "last_snapshot_id": "20261224",
            "snapshot_count": 1,
            "is_latest_version": True,
            "in_catalog": True,
            "pid": "pid-csv",
            "org_name": "農業部",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "char_count": 0,
            "chunk_count": 1,
            "official_token_count": 60,
            "hash": "a" * 40,
            "format_route": "csv_table",
            "parse_status": "ok",
            "error_reason": None,
            "parser_mode": "json_loads",
            "source_zip": "taic-20261224.zip",
        },
        # 7. empty (whitespace-only with non-zero official token count)
        {
            "rid": "taic__00-0000-0000-0000-000000000007",
            "resource_key": "00-0000-0000-0000-000000000007",
            "file_sha256": "0" * 64,
            "content_sha256": "7" * 64,
            "file_size_bytes": 50,
            "snapshot_ids": ["20261224"],
            "first_snapshot_id": "20261224",
            "last_snapshot_id": "20261224",
            "snapshot_count": 1,
            "is_latest_version": True,
            "in_catalog": True,
            "pid": "pid-empty-ws",
            "org_name": "宜蘭縣政府",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "char_count": 12,
            "chunk_count": 0,
            "official_token_count": 10,
            "hash": "9" * 40,
            "format_route": "empty",
            "parse_status": "ok",
            "error_reason": None,
            "parser_mode": "json_loads",
            "source_zip": "taic-20261224.zip",
        },
        # 8. empty (strict zero chars)
        {
            "rid": "taic__00-0000-0000-0000-000000000008",
            "resource_key": "00-0000-0000-0000-000000000008",
            "file_sha256": "9" * 64,
            "content_sha256": "8" * 64,
            "file_size_bytes": 20,
            "snapshot_ids": ["20261224"],
            "first_snapshot_id": "20261224",
            "last_snapshot_id": "20261224",
            "snapshot_count": 1,
            "is_latest_version": True,
            "in_catalog": True,
            "pid": "pid-empty-zero",
            "org_name": "中央銀行",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "char_count": 0,
            "chunk_count": 0,
            "official_token_count": 0,
            "hash": "8" * 40,
            "format_route": "empty",
            "parse_status": "ok",
            "error_reason": None,
            "parser_mode": "json_loads",
            "source_zip": "taic-20261224.zip",
        },
        # 9. Old snapshot only (must NOT appear in 20261224 denominators)
        {
            "rid": "taic__00-0000-0000-0000-000000000009",
            "resource_key": "00-0000-0000-0000-000000000009",
            "file_sha256": "8" * 64,
            "content_sha256": "9" * 64,
            "file_size_bytes": 100,
            "snapshot_ids": ["20261020"],
            "first_snapshot_id": "20261020",
            "last_snapshot_id": "20261020",
            "snapshot_count": 1,
            "is_latest_version": True,
            "in_catalog": False,
            "pid": None,
            "org_name": None,
            "license_category": None,
            "allow_public": None,
            "char_count": 100,
            "chunk_count": 1,
            "official_token_count": 99999,
            "hash": None,
            "format_route": "plain_text",
            "parse_status": "ok",
            "error_reason": None,
            "parser_mode": "json_loads",
            "source_zip": "taic-20261020.zip",
        },
    ]

    pad_cjk = "臺灣環境監測資料品質評估報告內容" * 7  # 112 CJK chars
    chunks_rows: list[dict[str, Any]] = [
        # ocr_wrapped file 1 (chunk 0 cover + chunk 1 body)
        {
            "rid": resources_rows[0]["rid"],
            "resource_key": resources_rows[0]["resource_key"],
            "file_sha256": "a" * 64,
            "chunk_index": 0,
            "text": "{text: 環境環境保護報告\ufffd\ue001" + pad_cjk,
            "chunk_hash": "h1",
        },
        {
            "rid": resources_rows[0]["rid"],
            "resource_key": resources_rows[0]["resource_key"],
            "file_sha256": "a" * 64,
            "chunk_index": 1,
            "text": pad_cjk + "水質水質與空氣空氣{text:異常\U000f0001}",
            "chunk_hash": "h2",
        },
        # ocr_wrapped file 2 (no ABAB, ends wrapper)
        {
            "rid": resources_rows[1]["rid"],
            "resource_key": resources_rows[1]["resource_key"],
            "file_sha256": "b" * 64,
            "chunk_index": 0,
            "text": "{text: 正常報告內文一一沒有雙字重複" + pad_cjk + "}",
            "chunk_hash": "h3",
        },
        # plain_text open control (has newlines, 1 ABAB in chunk 1, clean chunk 0)
        {
            "rid": resources_rows[2]["rid"],
            "resource_key": resources_rows[2]["resource_key"],
            "file_sha256": "c" * 64,
            "chunk_index": 0,
            "text": "農業試驗報告標題\n第一段內容\n" + pad_cjk,
            "chunk_hash": "h4",
        },
        {
            "rid": resources_rows[2]["rid"],
            "resource_key": resources_rows[2]["resource_key"],
            "file_sha256": "c" * 64,
            "chunk_index": 1,
            "text": "後續補充說明\n討論討論後定案\n" + pad_cjk,
            "chunk_hash": "h5",
        },
        # plain_text restricted
        {
            "rid": resources_rows[3]["rid"],
            "resource_key": resources_rows[3]["resource_key"],
            "file_sha256": "d" * 64,
            "chunk_index": 0,
            "text": "交通統計年報\n摘要說明\n第二行內容",
            "chunk_hash": "h6",
        },
        # pseudo_json
        {
            "rid": resources_rows[4]["rid"],
            "resource_key": resources_rows[4]["resource_key"],
            "file_sha256": "e" * 64,
            "chunk_index": 0,
            "text": "[{Name:典藏品甲, Desc:文物說明}]",
            "chunk_hash": "h7",
        },
        # csv_table
        {
            "rid": resources_rows[5]["rid"],
            "resource_key": resources_rows[5]["resource_key"],
            "file_sha256": "f" * 64,
            "chunk_index": 0,
            "text": "a,b,c,d\n1,2,3,4\n5,6,7,8",
            "chunk_hash": "h8",
        },
        # old snapshot only (should be ignored)
        {
            "rid": resources_rows[8]["rid"],
            "resource_key": resources_rows[8]["resource_key"],
            "file_sha256": "8" * 64,
            "chunk_index": 0,
            "text": "舊快快照快照應該被忽略",
            "chunk_hash": "h9",
        },
    ]

    char_sums: dict[str, int] = {}
    for ch in chunks_rows:
        ch["char_count"] = len(ch["text"])
        char_sums[ch["file_sha256"]] = char_sums.get(ch["file_sha256"], 0) + ch["char_count"]

    for row in resources_rows:
        if row["chunk_count"] > 0:
            row["char_count"] = char_sums[row["file_sha256"]]

    pq.write_table(
        pa.Table.from_pylist(resources_rows, schema=RESOURCES_SCHEMA), db_root / "resources.parquet"
    )
    pq.write_table(
        pa.Table.from_pylist(chunks_rows, schema=CHUNKS_SCHEMA), db_root / "chunks.parquet"
    )

    ingest_report = {
        "schema_version": 1,
        "latest_snapshot_id": "20261224",
        "snapshots": [
            {
                "snapshot_id": "20261224",
                "archive_filename": "taic-20261224.zip",
                "snapshot_zip_sha256": "1234567890abcdef" * 4,
                "file_count": 8,
            }
        ],
        "totals": {
            "catalog_resources_total": 10,
            "matched_catalog_unique_keys": 8,
            "catalog_missing_from_latest_snapshot": 2,
        },
    }
    (db_root / "ingest_report.json").write_text(json.dumps(ingest_report), encoding="utf-8")

    datasets = [
        {
            "pid": "pid-ocr-1",
            "org_name": "環境部",
            "title": "環保專案成果報告1(98年度專案)",
            "release_year_start": "2009",
            "release_year_end": "2009",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "gov_type": "中央",
        },
        {
            "pid": "pid-ocr-2",
            "org_name": "環境部",
            "title": "環保專案成果報告2(113年度專案)",
            "release_year_start": "2024",
            "release_year_end": "2024",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "gov_type": "中央",
        },
        {
            "pid": "pid-plain-open",
            "org_name": "農業部",
            "title": "農業試驗公開報告",
            "release_year_start": "['2021']",
            "release_year_end": "['2022']",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "gov_type": "中央",
        },
        {
            "pid": "pid-plain-res",
            "org_name": "交通部",
            "title": "交通統計年報",
            "release_year_start": "N",
            "release_year_end": "N",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "gov_type": "中央",
        },
        {
            "pid": "pid-pseudo",
            "org_name": "文化部",
            "title": "典藏資料",
            "release_year_start": "2020",
            "release_year_end": "2020",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "gov_type": "中央",
        },
        {
            "pid": "pid-csv",
            "org_name": "農業部",
            "title": "農業統計表",
            "release_year_start": "['2025']",
            "release_year_end": "['2025']",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "gov_type": "中央",
        },
        {
            "pid": "pid-empty-ws",
            "org_name": "宜蘭縣政府",
            "title": "縣府公報",
            "release_year_start": "2023",
            "release_year_end": "2023",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "gov_type": "地方",
        },
        {
            "pid": "pid-empty-zero",
            "org_name": "中央銀行",
            "title": "金融簡報",
            "release_year_start": "2022",
            "release_year_end": "2022",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "gov_type": "中央",
        },
    ]
    (catalog_dir / "datasets.json").write_text(json.dumps(datasets), encoding="utf-8")

    resources_cat = [
        {
            "rid": row["rid"],
            "resource_key": row["resource_key"],
            "pid": row["pid"],
            "file_format": "JSON" if row["format_route"] == "ocr_wrapped" else "PDF",
            "size": 1020 if row["format_route"] == "ocr_wrapped" else 500,
            "json_size": 1000 if row["format_route"] == "ocr_wrapped" else 400,
        }
        for row in resources_rows[:8]
    ]
    (catalog_dir / "resources.json").write_text(json.dumps(resources_cat), encoding="utf-8")

    return db_root, catalog_dir, out_dir, private_dir


def test_parse_release_year_and_band() -> None:
    assert parse_release_year("2024") == 2024
    assert parse_release_year("['2021']") == 2021
    assert parse_release_year('["2015"]') == 2015
    assert parse_release_year(2009) == 2009
    assert parse_release_year("N") is None
    assert parse_release_year(None) is None
    assert parse_release_year("1644") is None
    assert parse_release_year(True) is None
    assert parse_release_year("['2020', '2021']") is None

    assert year_band(1995) == "<=1999"
    assert year_band(2002) == "2000-2004"
    assert year_band(2009) == "2005-2009"
    assert year_band(2012) == "2010-2014"
    assert year_band(2018) == "2015-2019"
    assert year_band(2024) == "2020-2025"
    assert year_band(2026) == "2026+"
    assert year_band(None) == "unknown"


def test_analyze_chunk_text_signals_and_exclusions() -> None:
    # Includes resource_key so duplicate file_sha256 across resources stay separated.
    assert CHUNKS_SCHEMA_COLS == (
        "resource_key",
        "file_sha256",
        "chunk_index",
        "text",
        "char_count",
    )

    # Single-char AA (一一, 年年) MUST NOT trigger ABAB (A != B); ABAB (環境環境) MUST trigger.
    # AAAABAB MUST still detect ABAB!
    sig = analyze_chunk_text(
        "{text: 一一年年環境環境AAAA台灣台灣\ufffd\ue000\U000f0001\x07",
        chunk_index=0,
        is_last_chunk=False,
    )
    assert sig.has_newline is False
    assert sig.starts_ocr_wrapper is True
    assert sig.ends_ocr_wrapper is False
    assert sig.has_embedded_ocr_wrapper is False
    assert sig.abab_hits == 2
    assert sig.replacement_chars == 1
    assert sig.pua_bmp_chars == 1
    assert sig.pua_sup_chars == 1
    assert sig.control_chars == 1
    assert sig.cjk_chars == 12

    # Body chunk with embedded wrapper + newline + closing brace + ABABAB (1 non-overlapping)
    sig2 = analyze_chunk_text(
        "前文\n{text: 甲乙甲乙甲乙}",
        chunk_index=2,
        is_last_chunk=True,
    )
    assert sig2.has_newline is True
    assert sig2.starts_ocr_wrapper is False
    assert sig2.ends_ocr_wrapper is True
    assert sig2.has_embedded_ocr_wrapper is True
    assert sig2.abab_hits == 1
    assert sig2.replacement_chars == 0
    assert sig2.pua_bmp_chars == 0
    assert sig2.pua_sup_chars == 0
    assert sig2.control_chars == 0


def test_wilson_interval_and_quantiles() -> None:
    ci = wilson_interval(0, 10)
    assert ci is not None
    assert ci["low"] == 0.0
    assert 0.2 < ci["high"] < 0.35

    ci_half = wilson_interval(50, 100)
    assert ci_half is not None
    assert 0.39 < ci_half["low"] < 0.41
    assert 0.59 < ci_half["high"] < 0.61

    assert wilson_interval(0, 0) is None
    assert quantiles([]) is None
    q = quantiles([1.0, 2.0, 3.0, 4.0, 5.0])
    assert q is not None
    assert q["min"] == 1.0
    assert q["p50"] == 3.0
    assert q["max"] == 5.0


def test_assert_no_local_paths() -> None:
    assert_no_local_paths({"ok": "taic-20261224.zip", "snapshot_id": "20261224"})
    for bad in [
        {"p": "/Users/calvinku/secret"},
        {"p": "/Volumes/WD18T/taic"},
        {"p": "file:///tmp/x"},
        {"p": "/private/var/folders/abc"},
    ]:
        with pytest.raises(LocalPathLeakError):
            assert_no_local_paths(bad)


def test_run_audit_fails_closed_in_github_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_root, catalog_dir, out_dir, private_dir = _write_synthetic_workspace(tmp_path)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(LocalOnlyError):
        run_audit(
            duckdb_root=db_root,
            catalog_dir=catalog_dir,
            output_dir=out_dir,
            private_dir=private_dir,
            snapshot_id="20261224",
            workers=1,
            sample_seed=42,
        )


def test_run_audit_end_to_end_and_apply_review(tmp_path: Path) -> None:
    db_root, catalog_dir, out_dir, private_dir = _write_synthetic_workspace(tmp_path)
    audit = run_audit(
        duckdb_root=db_root,
        catalog_dir=catalog_dir,
        output_dir=out_dir,
        private_dir=private_dir,
        snapshot_id="20261224",
        workers=1,
        sample_seed=42,
    )

    # Required top-level contract
    assert audit["schema_version"] == 2
    assert audit["method_version"] == "content_audit_v2"
    assert audit["snapshot_id"] == "20261224"
    assert audit["snapshot_zip_sha256"] == "1234567890abcdef" * 4
    assert audit["section_title"]["zh"] == "文本健康與 OCR 異常訊號"
    assert audit["publication_policy"]["separate_from_telemetry_json"] is True
    assert audit["publication_policy"]["first_upload_requires_calvin_approval"] is True

    # Closed denominators (old snapshot row excluded!)
    denom = audit["denominators"]
    assert denom["total_files"] == 8
    assert denom["analyzable_files"] == 6
    assert denom["empty_files"] == 2
    assert denom["total_chunks"] == 8
    assert denom["official_token_files_present"] == 7
    assert denom["official_token_files_missing"] == 1
    assert denom["total_official_tokens"] == 1070
    assert denom["format_route_closure_verified"] is True

    # Format routes sum strictly to 1.0
    routes = audit["format_routes"]
    assert sum(r["file_count"] for r in routes.values()) == 8
    assert abs(sum(r["file_share"]["rate"] for r in routes.values()) - 1.0) < 1e-6
    assert sum(r["official_token_count"] for r in routes.values()) == 1070

    # Primary comparison: ocr_wrapped vs plain_text_open_control
    ocr = audit["primary_comparison"]["ocr_wrapped"]
    ctrl = audit["primary_comparison"]["plain_text_open_control"]
    assert ocr["file_count"] == 2
    assert ocr["doc_newline_missing_share"]["numerator"] == 2
    assert ocr["doc_newline_missing_share"]["rate"] == 1.0
    assert ocr["chunk_abab_hit_rate"]["numerator"] == 2
    assert ocr["chunk_abab_hit_rate"]["denominator"] == 3
    assert ocr["token_to_char"]["excluded_null_token_docs"] == 1
    assert ocr["replacement_char_count"] == 1
    assert ocr["pua_char_count"] == 2
    assert ocr["size_over_json_size"]["p50"] == 1.02

    assert ctrl["file_count"] == 1
    assert ctrl["doc_newline_missing_share"]["rate"] == 0.0
    assert ctrl["chunk_abab_hit_rate"]["numerator"] == 1
    assert ctrl["chunk_abab_hit_rate"]["denominator"] == 2

    # Empty breakdown distinguishes zero-char vs whitespace-only + non-zero official tokens
    empty_b = audit["slices"]["empty_breakdown"]
    assert empty_b["empty_files"] == 2
    assert empty_b["zero_char_files"] == 1
    assert empty_b["whitespace_only_files"] == 1
    assert empty_b["empty_with_nonzero_official_tokens"] == 1

    # Year parsing handles both '2009' and "['2021']" and 'N'
    years = audit["slices"]["ocr_wrapped_by_year"]
    assert "2009" in years
    assert "2024" in years
    assert "unknown" not in years

    # No restricted text / excerpts / local paths leaked into public outputs
    json_path = out_dir / "content_audit.json"
    report_path = out_dir / "content_audit_report.md"
    assert json_path.is_file()
    assert report_path.is_file()
    json_text = json_path.read_text(encoding="utf-8")
    report_text = report_path.read_text(encoding="utf-8")
    for forbidden_snippet in [
        "環境環境保護報告",
        "水質水質與空氣空氣",
        "討論討論後定案",
        str(tmp_path),
    ]:
        assert forbidden_snippet not in json_text
        assert forbidden_snippet not in report_text

    # Private ABAB sample file created with 0600 permissions inside private_dir
    sample_file = private_dir / "abab_sample_private.jsonl"
    assert sample_file.is_file()
    mode = stat.S_IMODE(os.stat(sample_file).st_mode)
    assert mode == 0o600
    samples = [json.loads(line) for line in sample_file.read_text(encoding="utf-8").splitlines()]
    assert len(samples) == 3  # 2 ocr_wrapped chunks + 1 plain_text open chunk
    assert audit["calibration_sample"]["review_status"] == "pending_model"

    # Simulate Calvin completing local review (labels only, zero excerpts)
    labels_file = private_dir / "abab_labels_private.jsonl"
    assert "true_ocr_double_or_garble" in CALIBRATION_LABEL_CODES
    label_rows = [
        {"sample_id": samples[0]["sample_id"], "label": "true_ocr_double_or_garble"},
        {"sample_id": samples[1]["sample_id"], "label": "header_toc_or_template_repeat"},
        {"sample_id": samples[2]["sample_id"], "label": "legit_lexical_reduplication"},
    ]
    labels_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in label_rows) + "\n",
        encoding="utf-8",
    )
    updated = apply_human_review(
        audit_json_path=json_path,
        report_md_path=report_path,
        private_dir=private_dir,
    )
    cal = updated["calibration_sample"]
    assert cal["review_status"] == "human_reviewed"
    assert cal["labeled_count"] == 3
    assert cal["overall_precision"]["numerator"] == 1
    assert cal["overall_precision"]["denominator"] == 3
    assert cal["false_positive_counts"]["header_toc_or_template_repeat"] == 1
    assert cal["false_positive_counts"]["legit_lexical_reduplication"] == 1

    # Ensure updated JSON still has zero snippets
    updated_text = json_path.read_text(encoding="utf-8")
    for forbidden_snippet in [
        "環境環境保護報告",
        "水質水質與空氣空氣",
        "討論討論後定案",
        str(tmp_path),
    ]:
        assert forbidden_snippet not in updated_text


def test_run_audit_fails_closed_on_pii_in_metadata(tmp_path: Path) -> None:
    db_root, catalog_dir, out_dir, private_dir = _write_synthetic_workspace(tmp_path)
    ds_path = catalog_dir / "datasets.json"
    datasets = json.loads(ds_path.read_text(encoding="utf-8"))
    datasets[0]["title"] = "報告聯絡人 test.user@example.gov.tw"
    ds_path.write_text(json.dumps(datasets, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(PiiLeakError):
        run_audit(
            duckdb_root=db_root,
            catalog_dir=catalog_dir,
            output_dir=out_dir,
            private_dir=private_dir,
            snapshot_id="20261224",
            workers=1,
            sample_seed=42,
        )


def test_run_audit_handles_duplicate_file_sha256_across_resource_keys(tmp_path: Path) -> None:
    db_root, catalog_dir, out_dir, private_dir = _write_synthetic_workspace(tmp_path)
    res_tbl = pq.read_table(db_root / "resources.parquet").to_pylist()
    chk_tbl = pq.read_table(db_root / "chunks.parquet").to_pylist()

    dup_res = dict(res_tbl[3])  # plain_text restricted (sha = "d"*64)
    dup_res["rid"] = "taic__00-0000-0000-0000-000000000010"
    dup_res["resource_key"] = "00-0000-0000-0000-000000000010"
    res_tbl.append(dup_res)

    dup_chk = dict(chk_tbl[5])  # chunk for resource 4 (sha = "d"*64)
    dup_chk["rid"] = dup_res["rid"]
    dup_chk["resource_key"] = dup_res["resource_key"]
    dup_chk["chunk_hash"] = "h10"
    chk_tbl.append(dup_chk)

    pq.write_table(
        pa.Table.from_pylist(res_tbl, schema=RESOURCES_SCHEMA),
        db_root / "resources.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(chk_tbl, schema=CHUNKS_SCHEMA),
        db_root / "chunks.parquet",
    )
    ir_path = db_root / "ingest_report.json"
    ir = json.loads(ir_path.read_text(encoding="utf-8"))
    ir["snapshots"][0]["file_count"] = 9
    ir_path.write_text(json.dumps(ir), encoding="utf-8")

    audit = run_audit(
        duckdb_root=db_root,
        catalog_dir=catalog_dir,
        output_dir=out_dir,
        private_dir=private_dir,
        snapshot_id="20261224",
        workers=1,
        sample_seed=42,
    )
    assert audit["denominators"]["total_files"] == 9
    assert audit["denominators"]["distinct_file_sha256"] == 8
    assert audit["denominators"]["exact_byte_duplicate_files"] == 1
    assert audit["denominators"]["total_chunks"] == 9


def test_model_decisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from analysis import content_audit as ca

    db, catalog, out, private = _write_synthetic_workspace(tmp_path)
    audit = run_audit(
        duckdb_root=db,
        catalog_dir=catalog,
        output_dir=out,
        private_dir=private,
        workers=1,
        sample_seed=42,
    )
    monkeypatch.setattr(ca, "RELEASE_COMMIT", None)
    with pytest.raises(ca.ContentAuditError):
        ca.decide_abab(out, private, tmp_path, tmp_path, tmp_path)
    monkeypatch.setattr(ca, "RELEASE_COMMIT", "a" * 40)

    def fake(run: Path, *args: Any) -> None:
        requests = [json.loads(s) for s in (run / "input.jsonl").read_text().splitlines()]
        rows = []
        for i, req in enumerate(requests):
            opts = list(req["request"]["questions"]["abab"]["criteria"])
            rows.append(
                dict(
                    sample_id=req["sample_id"],
                    run_id="fake",
                    method_version=ca.DECISION_METHOD,
                    input_sha256=ca._hash_json(req["request"]),
                    weights_manifest_sha256=ca.WEIGHTS_SHA,
                    status="failed" if i == 0 else "ok",
                    error_code="FAIL" if i == 0 else None,
                    question="abab",
                    options=opts,
                    probabilities=None
                    if i == 0
                    else [0.5, 0.5, 0, 0, 0, 0]
                    if i == 1
                    else [1, 0, 0, 0, 0, 0],
                )
            )
        ca._atomic_write_private_jsonl(run / "results.jsonl", rows)
        (run / "manifest.json").write_text(
            json.dumps(
                dict(
                    run_id="fake",
                    model={"weights_manifest_sha256": ca.WEIGHTS_SHA},
                    input_sha256=ca._digest(run / "input.jsonl"),
                    method_version=ca.DECISION_METHOD,
                )
            )
        )

    monkeypatch.setattr(ca, "_run_decider", fake)

    def execute() -> dict[str, Any]:
        return ca.decide_abab(out, private, tmp_path, tmp_path, tmp_path)

    summary = execute()
    assert summary["counts"]["failed"] == summary["counts"]["ambiguous"] == 1
    assert sum(summary["counts"].values()) == audit["calibration_sample"]["total_sampled"]
    assert sum(summary["weighted_shares"].values()) == pytest.approx(1)
    assert execute() == summary
    report = (out / ca.CONTENT_REPORT_FILENAME).read_text()
    assert ca.WEIGHTS_REVISION in report and "| 推論失敗 |" in report
    public = (out / ca.CONTENT_AUDIT_FILENAME).read_text()
    assert "環境環境" not in public and "sample_id" not in public and "fake" not in public
    assert json.loads(public)["calibration_sample"]["overall_precision"] is None
    run = next((private / "decisions").iterdir())
    assert not (run.stat().st_mode & 0o077)
    assert ca.compare_decisions(run, run)["flips"] == 0
    results = run / "results.jsonl"
    lines = results.read_text().splitlines()
    for corrupt in (
        lines[:-1],
        lines + [lines[0]],
        [*lines[:-1], json.dumps({**json.loads(lines[-1]), "probabilities": [float("nan")] * 6})],
    ):
        results.write_text("\n".join(corrupt))
        with pytest.raises(ca.ContentAuditError):
            execute()
    assert (out / ca.CONTENT_AUDIT_FILENAME).read_text() == public


def test_decision_comparison_tracks_changes(tmp_path: Path) -> None:
    from analysis.content_audit import compare_decisions

    before, after = tmp_path / "v1", tmp_path / "v2"

    def write(folder: Path, rows: list[tuple[str, str, list[float] | None]]) -> None:
        folder.mkdir()
        (folder / "decisions.jsonl").write_text(
            "".join(
                json.dumps(dict(sample_id=k, label=label, probabilities=p)) + "\n"
                for k, label, p in rows
            )
        )

    a = [0.75, 0.25, 0, 0, 0, 0]
    b = [0.25, 0.75, 0, 0, 0, 0]
    first, second = list(CALIBRATION_LABEL_CODES)[:2]
    write(
        before,
        [("same", first, a), ("flip", first, a), ("lost", first, a), ("missing", "failed", None)],
    )
    write(
        after, [("flip", second, b), ("new", second, b), ("same", first, a), ("missing", first, a)]
    )
    assert compare_decisions(before, after) == dict(
        added=1, removed=1, paired=2, failed_pairs=1, flips=1, mean_tv=0.25
    )


def test_run_decider_uses_pinned_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from analysis import content_audit as ca

    repo, run = tmp_path / "runtime", tmp_path / "run"
    repo.mkdir()
    run.mkdir()
    runner = repo / "run.py"
    runner.write_text(
        "import os, pathlib, sys\n"
        "out = pathlib.Path(sys.argv[4])\n"
        "assert os.environ['HF_HUB_OFFLINE'] == '1'\n"
        "(out / 'argv.txt').write_text('\\n'.join(sys.argv[1:]))\n"
        "if (out / 'finish').exists(): (out / 'results.jsonl').write_text('')\n"
        "sys.exit(int((out / 'code').read_text()))\n"
    )

    def git(*args: str) -> str:
        ident = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        return subprocess.check_output(["git", "-C", str(repo), *ident, *args], text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "x")
    monkeypatch.setattr(ca, "RELEASE_COMMIT", git("rev-parse", "HEAD"))

    def execute(code: int) -> None:
        (run / "code").write_text(str(code))
        ca._run_decider(run, Path(sys.executable), runner, tmp_path / "weights")

    with pytest.raises(ca.ContentAuditError):
        execute(1)  # no results: a real failure
    with pytest.raises(ca.ContentAuditError):
        execute(0)  # success without results is also a failure
    (run / "finish").touch()
    execute(1)  # complete results with failed rows stay in the denominator
    assert (run / "argv.txt").read_text().splitlines() == [
        "batch",
        ca.MODEL_ID,
        str(tmp_path / "weights"),
        str(run),
        "--input",
        str(run / "input.jsonl"),
        "--method-version",
        ca.DECISION_METHOD,
    ]
    assert (run / "runner.log").stat().st_mode & 0o077 == 0

    (repo / "stray.py").touch()
    with pytest.raises(ca.ContentAuditError):
        execute(0)
    (repo / "stray.py").unlink()
    monkeypatch.setattr(ca, "RELEASE_COMMIT", "a" * 40)
    with pytest.raises(ca.ContentAuditError):
        execute(0)
