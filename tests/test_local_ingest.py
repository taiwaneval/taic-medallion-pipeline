"""Offline synthetic-zip tests for local TAIC snapshot ingestion (TAI-691)."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from typer.testing import CliRunner

from taic_pipe.bronze import catalog, local_ingest
from taic_pipe.cli import app
from taic_pipe.pii import scan_public_record_for_pii

runner = CliRunner()


def _make_zip(
    zip_path: Path,
    members: dict[str, bytes],
    *,
    date_time: tuple[int, int, int, int, int, int] = (2026, 8, 24, 12, 0, 0),
) -> str:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in sorted(members.items()):
            info = zipfile.ZipInfo(filename=name, date_time=date_time)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)
    return hashlib.sha256(zip_path.read_bytes()).hexdigest()


def _json_member(
    content: Any,
    *,
    title: str = "合成測試資料集",
    description: str = "Synthetic description",
    license_name: str = "政府資料開放授權條款-第1版",
) -> bytes:
    payload = {
        "title": title,
        "description": description,
        "keywords": "測試",
        "license": license_name,
        "size": "1 KB",
        "content": content,
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _write_catalog(
    catalog_dir: Path,
    datasets: list[dict[str, Any]],
    resources: list[dict[str, Any]],
) -> None:
    catalog_dir.mkdir(parents=True, exist_ok=True)
    (catalog_dir / "datasets.json").write_text(
        json.dumps(datasets, ensure_ascii=False), encoding="utf-8"
    )
    (catalog_dir / "resources.json").write_text(
        json.dumps(resources, ensure_ascii=False), encoding="utf-8"
    )
    (catalog_dir / "superseded_history.json").write_text("{}", encoding="utf-8")


def _rk(suffix: str) -> str:
    """Build a realistic 30-char truncated UUID suffix matching rid[6:]."""
    assert len(suffix) == 30
    return suffix


KEY_A = _rk("00-0001-4000-8000-000000000001")
KEY_B = _rk("00-0002-4000-8000-000000000002")
KEY_C = _rk("00-0003-4000-8000-000000000003")
KEY_D = _rk("00-0004-4000-8000-000000000004")
KEY_E = _rk("00-0005-4000-8000-000000000005")
KEY_F = _rk("00-0006-4000-8000-000000000006")
KEY_G = _rk("00-0007-4000-8000-000000000007")
KEY_H = _rk("00-0008-4000-8000-000000000008")
KEY_I = _rk("00-0009-4000-8000-000000000009")
KEY_J = _rk("00-0010-4000-8000-000000000010")
KEY_K = _rk("00-0011-4000-8000-000000000011")
KEY_MISSING = _rk("00-0099-4000-8000-000000000099")


def _rid(prefix: str, key: str) -> str:
    assert len(prefix) == 6
    return f"{prefix}{key}"


def _sample_catalog(catalog_dir: Path) -> None:
    datasets = [
        {
            "pid": "11111111-1111-4111-8111-111111111111",
            "org_name": "環境部",
            "license_category": "ogdl-1.0",
            "allow_public": True,
        },
        {
            "pid": "22222222-2222-4222-8222-222222222222",
            "org_name": "文化部",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
        },
    ]
    resources = [
        {
            "pid": datasets[0]["pid"],
            "rid": _rid("abcdef", KEY_A),
            "resource_key": KEY_A,
            "hash": "a" * 40,
            "official_token_count": 100,
            "license_category": "ogdl-1.0",
            "allow_public": True,
        },
        {
            "pid": datasets[1]["pid"],
            "rid": _rid("123456", KEY_B),
            "resource_key": KEY_B,
            "hash": "b" * 40,
            "official_token_count": 200,
            "license_category": "taic-sovereign-only",
            "allow_public": False,
        },
        {
            "pid": datasets[0]["pid"],
            "rid": _rid("fedcba", KEY_C),
            "resource_key": KEY_C,
            "hash": "c" * 40,
            "official_token_count": 50,
            "license_category": "ogdl-1.0",
            "allow_public": True,
        },
        {
            "pid": datasets[0]["pid"],
            "rid": _rid("999999", KEY_MISSING),
            "resource_key": KEY_MISSING,
            "hash": "d" * 40,
            "official_token_count": 350,
            "license_category": "ogdl-1.0",
            "allow_public": True,
        },
    ]
    _write_catalog(catalog_dir, datasets, resources)


@pytest.mark.parametrize("flag_value", ["true", "TRUE", " true "])
def test_refuses_github_actions_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag_value: str
) -> None:
    archive_dir = tmp_path / "archives"
    catalog_dir = tmp_path / "catalog"
    output_dir = tmp_path / "out"
    _sample_catalog(catalog_dir)
    _make_zip(archive_dir / "taic-20260824.zip", {f"{KEY_A}.json": _json_member("hello")})
    monkeypatch.setenv("GITHUB_ACTIONS", flag_value)

    with pytest.raises(local_ingest.LocalOnlyError):
        local_ingest.ingest_local_snapshots(
            archive_root=archive_dir,
            catalog_dir=catalog_dir,
            output_dir=output_dir,
        )
    assert not output_dir.exists()

    result = runner.invoke(
        app,
        [
            "bronze",
            "ingest-local",
            "--archive-root",
            str(archive_dir),
            "--catalog-dir",
            str(catalog_dir),
            "--output-dir",
            str(output_dir),
        ],
    )
    assert result.exit_code != 0
    assert "GITHUB_ACTIONS" in result.output or "local" in result.output.lower()
    assert not output_dir.exists()


def test_ingest_normal_errors_routes_chunking_and_duckdb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    archive_dir = tmp_path / "archives"
    catalog_dir = tmp_path / "catalog"
    output_dir = tmp_path / "out"
    _sample_catalog(catalog_dir)

    secret_phrase = "SECRET_SYNTHETIC_BODY_TOKEN_XYZ"
    pii_email = "person@example.org"
    pii_phone = "0912-345-678"
    preserved_text = (
        f"第一段保留注音ㄧ與聲調ˋˊˇ˙以及泰文ไทย與私用字\ue000還有未通過數：0。\n\n"
        f"第二段內含 {secret_phrase} 與 {pii_email} 與 {pii_phone}。"
    )
    ocr_text = "{text:" + "測試文字。" * 400 + "}"
    pseudo_json_text = '[{"id": 1, "desc": "典藏品描述文字內容"}]'
    csv_text = "欄位一,欄位二,欄位三,欄位四\n1,2,3,4\n5,6,7,8"

    members = {
        f"{KEY_A}.json": _json_member(preserved_text, title=f"TITLE_{secret_phrase}"),
        f"{KEY_B}.json": _json_member(ocr_text),
        f"{KEY_C}.json": _json_member(pseudo_json_text),
        f"{KEY_D}.json": _json_member(csv_text),
        f"{KEY_E}.json": _json_member("   \n\f  "),
        f"{KEY_F}.json": _json_member(None),
        f"{KEY_G}.json": b"{broken json",
        f"{KEY_H}.json": b"\xff\xfe\x00invalid",
        f"{KEY_I}.json": b'["not", "an", "object"]',
        f"{KEY_J}.json": json.dumps({"title": "no content key"}).encode("utf-8"),
        f"{KEY_K}.json": _json_member(["list", "content"]),
    }
    _make_zip(archive_dir / "taic-20261224.zip", members)

    report = local_ingest.ingest_local_snapshots(
        archive_root=archive_dir,
        catalog_dir=catalog_dir,
        output_dir=output_dir,
    )

    resources_pq = output_dir / "resources.parquet"
    chunks_pq = output_dir / "chunks.parquet"
    duckdb_path = output_dir / "taic_local.duckdb"
    manifest_path = output_dir / "local_snapshot_manifest.json"
    report_path = output_dir / "ingest_report.json"

    for path in (resources_pq, chunks_pq, duckdb_path, manifest_path, report_path):
        assert path.exists(), f"missing {path}"

    # Verify Zstd compression on both Parquet files.
    assert pq.ParquetFile(resources_pq).metadata.row_group(0).column(0).compression == "ZSTD"
    assert pq.ParquetFile(chunks_pq).metadata.row_group(0).column(0).compression == "ZSTD"

    # Query via DuckDB from an unrelated working directory to prove absolute view paths work.
    monkeypatch.chdir(tmp_path)
    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        rows = con.execute(
            "SELECT resource_key, rid, pid, org_name, license_category, allow_public, "
            "in_catalog, official_token_count, hash, format_route, parse_status, error_reason, "
            "parser_mode, char_count, chunk_count FROM resources ORDER BY resource_key"
        ).fetchall()
        by_key = {row[0]: row for row in rows}
        assert len(by_key) == len(members)

        # Matched catalog row.
        row_a = by_key[KEY_A]
        assert row_a[1] == _rid("abcdef", KEY_A)
        assert row_a[2] == "11111111-1111-4111-8111-111111111111"
        assert row_a[3] == "環境部"
        assert row_a[4] == "ogdl-1.0"
        assert row_a[5] is True
        assert row_a[6] is True
        assert row_a[7] == 100
        assert row_a[8] == "a" * 40
        assert row_a[9] == "plain_text"
        assert row_a[10] == "ok"
        assert row_a[11] is None
        assert row_a[12] == "json_loads"
        assert row_a[13] > 0
        assert row_a[14] >= 1

        # Format routes.
        assert by_key[KEY_B][9] == "ocr_wrapped"
        assert by_key[KEY_B][14] >= 2  # bounded chunking for long OCR blob
        assert by_key[KEY_C][9] == "pseudo_json"
        assert by_key[KEY_D][9] == "csv_table"
        assert by_key[KEY_D][6] is False  # unmatched in catalog
        assert by_key[KEY_D][1] is None
        assert by_key[KEY_E][9] == "empty"
        assert by_key[KEY_E][10] == "ok"
        assert by_key[KEY_E][13] == 8  # normalized "   \n\n\n  " preserved; 0 chunks emitted
        assert by_key[KEY_E][14] == 0

        # Error rows remain in denominator with parse_status="error".
        assert by_key[KEY_F][10] == "error" and by_key[KEY_F][11] == "null_content"
        assert by_key[KEY_G][10] == "error" and by_key[KEY_G][11] == "invalid_json"
        assert by_key[KEY_H][10] == "error" and by_key[KEY_H][11] == "invalid_utf8"
        assert by_key[KEY_I][10] == "error" and by_key[KEY_I][11] == "invalid_root_type"
        assert by_key[KEY_J][10] == "error" and by_key[KEY_J][11] == "missing_content"
        assert by_key[KEY_K][10] == "error" and by_key[KEY_K][11] == "non_string_content"

        # Verify preserved text & non-destructive chunking.
        chunks_a = con.execute(
            "SELECT chunk_index, text, char_count, chunk_hash FROM chunks "
            "WHERE resource_key = ? ORDER BY chunk_index",
            [KEY_A],
        ).fetchall()
        joined_a = "\n".join(c[1] for c in chunks_a)
        assert "注音ㄧ與聲調ˋˊˇ˙" in joined_a
        assert "泰文ไทย" in joined_a
        assert "\ue000" in joined_a
        assert "未通過數：0" in joined_a
        assert secret_phrase in joined_a
        for idx, (chunk_idx, text, char_count, chunk_hash) in enumerate(chunks_a):
            assert chunk_idx == idx
            assert char_count == len(text)
            assert chunk_hash == hashlib.sha256(text.encode("utf-8")).hexdigest()

        # Verify OCR blob chunks stay bounded.
        max_ocr_chunk = con.execute(
            "SELECT max(char_count) FROM chunks WHERE resource_key = ?", [KEY_B]
        ).fetchone()
        assert max_ocr_chunk is not None
        assert max_ocr_chunk[0] <= local_ingest.DEFAULT_MAX_CHUNK_CHARS

        # Verify error/empty files produce 0 chunks.
        err_chunk_count = con.execute(
            "SELECT count(*) FROM chunks WHERE resource_key IN (?, ?, ?, ?, ?, ?, ?)",
            [KEY_E, KEY_F, KEY_G, KEY_H, KEY_I, KEY_J, KEY_K],
        ).fetchone()
        assert err_chunk_count == (0,)
    finally:
        con.close()

    # Zero corpus text, title, or PII in manifest or report.
    manifest_raw = manifest_path.read_text(encoding="utf-8")
    report_raw = report_path.read_text(encoding="utf-8")
    for leaked in (secret_phrase, pii_email, pii_phone, "典藏品描述文字內容"):
        assert leaked not in manifest_raw
        assert leaked not in report_raw

    manifest = json.loads(manifest_raw)
    scan_public_record_for_pii(manifest)
    scan_public_record_for_pii(report)

    # Strict manifest keys check: no 'hash'/'sha1' so SHA-256 is never compared to catalog SHA-1.
    assert set(manifest["files"][0].keys()) == {
        "snapshot_id",
        "snapshot_zip_sha256",
        "resource_key",
        "file_sha256",
        "content_sha256",
        "file_size_bytes",
        "parse_status",
    }

    # Verify compatibility with TAI-689 compute_local_lag().
    cat_resources = {
        r["rid"]: r for r in json.loads((catalog_dir / "resources.json").read_text("utf-8"))
    }
    lag = catalog.compute_local_lag(
        manifest_path=manifest_path,
        curr_resources=cat_resources,
        superseded_history={},
        detail_pending_datasets=0,
    )
    assert lag["local_files_total"] == len(members)
    assert lag["matched_files_count"] == 3  # KEY_A, KEY_B, KEY_C
    assert lag["missing_files_count"] == 1  # KEY_MISSING
    assert lag["missing_official_token_count"] == 350
    assert lag["local_only_files_count"] == len(members) - 3
    assert lag["hash_mismatches_count"] == 0


def test_ijson_streaming_fallback_low_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    archive_dir = tmp_path / "archives"
    catalog_dir = tmp_path / "catalog"
    out_json = tmp_path / "out_json"
    out_ijson = tmp_path / "out_ijson"
    _sample_catalog(catalog_dir)

    long_content = "串流解析測試句子。" * 80
    members = {
        f"{KEY_A}.json": _json_member(long_content),
        f"{KEY_B}.json": _json_member(None),
        f"{KEY_C}.json": b'{"title": "bad", "content": "unterminated',
    }
    _make_zip(archive_dir / "taic-20261224.zip", members)

    local_ingest.ingest_local_snapshots(
        archive_root=archive_dir,
        catalog_dir=catalog_dir,
        output_dir=out_json,
        streaming_threshold_bytes=10 * 1024 * 1024,
    )
    local_ingest.ingest_local_snapshots(
        archive_root=archive_dir,
        catalog_dir=catalog_dir,
        output_dir=out_ijson,
        streaming_threshold_bytes=16,
    )

    c1 = duckdb.connect(str(out_json / "taic_local.duckdb"), read_only=True)
    c2 = duckdb.connect(str(out_ijson / "taic_local.duckdb"), read_only=True)
    try:
        r1 = c1.execute(
            "SELECT resource_key, file_sha256, content_sha256, char_count, chunk_count, "
            "format_route, parse_status, error_reason, parser_mode FROM resources "
            "ORDER BY resource_key"
        ).fetchall()
        r2 = c2.execute(
            "SELECT resource_key, file_sha256, content_sha256, char_count, chunk_count, "
            "format_route, parse_status, error_reason, parser_mode FROM resources "
            "ORDER BY resource_key"
        ).fetchall()
        assert len(r1) == len(r2) == 3
        for a, b in zip(r1, r2, strict=True):
            assert a[:8] == b[:8]
            assert a[8] == "json_loads"
            assert b[8] == "ijson_stream"

        ch1 = c1.execute(
            "SELECT resource_key, chunk_index, text, chunk_hash FROM chunks "
            "ORDER BY resource_key, chunk_index"
        ).fetchall()
        ch2 = c2.execute(
            "SELECT resource_key, chunk_index, text, chunk_hash FROM chunks "
            "ORDER BY resource_key, chunk_index"
        ).fetchall()
        assert ch1 == ch2
    finally:
        c1.close()
        c2.close()


def test_cross_snapshot_tracking_superseded_and_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    archive_dir = tmp_path / "archives"
    catalog_dir = tmp_path / "catalog"
    output_dir = tmp_path / "out"
    _sample_catalog(catalog_dir)

    body_a = _json_member("檔案甲的內容。")
    body_b = _json_member("檔案乙的內容。")
    body_c = _json_member("檔案丙會被改名保留。")
    body_d = _json_member("檔案丁會被刪除。")
    body_a_v2 = _json_member("檔案甲的第二版內容。")

    # 20260824 and 20260826 have identical members but different zip container timestamps.
    snap1 = {f"{KEY_A}.json": body_a, f"{KEY_B}.json": body_b, f"{KEY_C}.json": body_c}
    _make_zip(archive_dir / "taic-20260824.zip", snap1, date_time=(2026, 8, 24, 1, 0, 0))
    _make_zip(archive_dir / "taic-20260826.zip", snap1, date_time=(2026, 8, 26, 2, 0, 0))
    # 20260925 adds KEY_D, supersedes KEY_C -> KEY_E (same exact bytes), keeps A and B.
    snap3 = {
        f"{KEY_A}.json": body_a,
        f"{KEY_B}.json": body_b,
        f"{KEY_E}.json": body_c,
        f"{KEY_D}.json": body_d,
    }
    _make_zip(archive_dir / "taic-20260925.zip", snap3)
    # 20261011 removes KEY_D (truly removed), mutates KEY_A content under same key, adds KEY_F.
    snap4 = {
        f"{KEY_A}.json": body_a_v2,
        f"{KEY_B}.json": body_b,
        f"{KEY_E}.json": body_c,
        f"{KEY_F}.json": _json_member("檔案己新增。"),
    }
    _make_zip(archive_dir / "taic-20261011.zip", snap4)

    report = local_ingest.ingest_local_snapshots(
        archive_root=archive_dir,
        catalog_dir=catalog_dir,
        output_dir=output_dir,
    )

    assert report["byte_identical_pairs"] == [
        {
            "from_snapshot_id": "20260824",
            "to_snapshot_id": "20260826",
            "member_count": 3,
            "same_zip_container_sha256": False,
        }
    ]
    transitions = {(t["from_snapshot_id"], t["to_snapshot_id"]): t for t in report["transitions"]}

    t12 = transitions[("20260824", "20260826")]
    assert (
        t12["added_count"] == 0 and t12["removed_count"] == 0 and t12["content_changed_count"] == 0
    )

    t23 = transitions[("20260826", "20260925")]
    assert t23["added_count"] == 2  # KEY_D, KEY_E
    assert t23["removed_count"] == 1  # KEY_C
    assert t23["superseded_count"] == 1  # KEY_C -> KEY_E
    assert t23["truly_removed_count"] == 0

    t34 = transitions[("20260925", "20261011")]
    assert t34["added_count"] == 1  # KEY_F
    assert t34["removed_count"] == 1  # KEY_D
    assert t34["superseded_count"] == 0
    assert t34["truly_removed_count"] == 1
    assert t34["content_changed_count"] == 1  # KEY_A v1 -> v2

    con = duckdb.connect(str(output_dir / "taic_local.duckdb"), read_only=True)
    try:
        a_rows = con.execute(
            "SELECT snapshot_ids, is_latest_version, first_snapshot_id, last_snapshot_id "
            "FROM resources WHERE resource_key = ? ORDER BY first_snapshot_id",
            [KEY_A],
        ).fetchall()
        assert len(a_rows) == 2
        assert a_rows[0] == (["20260824", "20260826", "20260925"], False, "20260824", "20260925")
        assert a_rows[1] == (["20261011"], True, "20261011", "20261011")

        b_rows = con.execute(
            "SELECT snapshot_ids, is_latest_version FROM resources WHERE resource_key = ?",
            [KEY_B],
        ).fetchall()
        assert b_rows == [(["20260824", "20260826", "20260925", "20261011"], True)]
    finally:
        con.close()

    # Manifest holds ONLY the latest snapshot's files (20261011: A, B, E, F).
    manifest = json.loads((output_dir / "local_snapshot_manifest.json").read_text("utf-8"))
    assert manifest["latest_snapshot_id"] == "20261011"
    assert [f["resource_key"] for f in manifest["files"]] == sorted([KEY_A, KEY_B, KEY_E, KEY_F])


def test_sha256sums_sidecar_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    archive_dir = tmp_path / "archives"
    catalog_dir = tmp_path / "catalog"
    output_dir = tmp_path / "out"
    _sample_catalog(catalog_dir)

    digest = _make_zip(
        archive_dir / "taic-20260824.zip", {f"{KEY_A}.json": _json_member("校驗測試。")}
    )
    (archive_dir / "SHA256SUMS").write_text(f"{digest}  taic-20260824.zip\n", encoding="utf-8")

    report = local_ingest.ingest_local_snapshots(
        archive_root=archive_dir,
        catalog_dir=catalog_dir,
        output_dir=output_dir,
    )
    assert report["snapshots"][0]["sha256sums_verified"] is True

    # Tampered SHA256SUMS fails closed.
    (archive_dir / "SHA256SUMS").write_text(f"{'0' * 64}  taic-20260824.zip\n", encoding="utf-8")
    with pytest.raises(local_ingest.LocalIngestError, match="SHA256SUMS"):
        local_ingest.ingest_local_snapshots(
            archive_root=archive_dir,
            catalog_dir=catalog_dir,
            output_dir=tmp_path / "out2",
        )


def test_cli_uses_taic_local_db_root_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    archive_dir = tmp_path / "archives"
    catalog_dir = tmp_path / "catalog"
    env_out = tmp_path / "ssd_root"
    _sample_catalog(catalog_dir)
    _make_zip(archive_dir / "taic-20260824.zip", {f"{KEY_A}.json": _json_member("CLI 測試。")})
    monkeypatch.setenv("TAIC_LOCAL_DB_ROOT", str(env_out))

    result = runner.invoke(
        app,
        [
            "bronze",
            "ingest-local",
            "--archive-root",
            str(archive_dir),
            "--catalog-dir",
            str(catalog_dir),
            "--json-summary",
        ],
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["totals"]["resources_rows"] == 1
    assert (env_out / "taic_local.duckdb").exists()
    assert (env_out / "local_snapshot_manifest.json").exists()
    assert os.environ["TAIC_LOCAL_DB_ROOT"] == str(env_out)
