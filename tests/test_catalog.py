"""Offline tests for the TAIC incremental catalog sync engine (TAI-689)."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from taic_pipe.bronze import catalog
from taic_pipe.cli import app
from taic_pipe.pii import scan_public_record_for_pii

runner = CliRunner()

PID_A = "00000000-0000-4000-8000-00000000000a"
PID_B = "00000000-0000-4000-8000-00000000000b"
PID_C = "00000000-0000-4000-8000-00000000000c"

RID_A1 = "abc123" + "a" * 30
RID_A2 = "def456" + "b" * 30
RID_B1 = "111222" + "c" * 30
RID_C1 = "333444" + "d" * 30

HASH_1 = "1" * 40
HASH_2 = "2" * 40
HASH_3 = "3" * 40

OGDL_ID = "84e91e83-6ac4-4d45-bf11-ad95bc1e0815"
TAIC_ID = "151885af-9431-477d-8d0f-e4391c31606c"


def _export_row(
    pid: str,
    *,
    title: str = "合成資料集",
    description: str = "測試說明",
    keywords: str = "測試,資料",
    size: str = "1.5 KB",
    license_name: str = "政府資料開放授權條款",
    od_type: str = "Y",
    org_name: str = "測試機關",
    created_date: str = "2026-06-23 11:11:27.000000",
    modified: str = "2026-12-01 10:00:00",
) -> dict[str, Any]:
    return {
        "資料集識別碼": pid,
        "資料集名稱": title,
        "資料集描述": description,
        "關鍵字": keywords,
        "資料集檔案大小": size,
        "授權方式": license_name,
        "是否為開放資料": od_type,
        "資料提供機關": org_name,
        "上架時間": {
            "date": created_date,
            "timezone_type": 3,
            "timezone": "Asia/Taipei",
        },
        "最近修改時間": modified,
    }


def _detail_payload(
    pid: str,
    *,
    title: str = "合成資料集",
    description: str = "聯絡 officer@example.gov.tw 或 0912-345-678，證號 A123456789。",
    license_id: str = OGDL_ID,
    license_name: str = "政府資料開放授權條款",
    od_type: str = "Y",
    extras_as_dict: bool = False,
    all_size: int | str = "1536",
    all_token_count: int | str = "300",
    changed: str = "2026-12-01 10:00:00",
    metadata_changed: str = "2026-12-01 10:00:00",
    resources: list[dict[str, Any]] | None = None,
    url: str | None = None,
) -> dict[str, Any]:
    extras: list[dict[str, Any]] | dict[str, Any]
    if extras_as_dict:
        extras = {
            "od_type": od_type,
            "application_tag": "環境資源",
            "language_tag": "zh-TW",
            "author_secret": "should-be-dropped",
        }
    else:
        extras = [
            {"key": "od_type", "value": od_type},
            {"key": "application_tag", "value": "環境資源"},
            {"key": "language_tag", "value": "zh-TW"},
            {"key": "author_secret", "value": "should-be-dropped"},
        ]

    if resources is None:
        resources = [
            {
                "rid": RID_A1,
                "name": "主檔",
                "description": "承辦 02-2345-6789",
                "file_format": "JSON",
                "size": "1536",
                "hash": HASH_1,
                "json_path": (
                    f"resources_json_revision/{RID_A1[0:3]}/{RID_A1[3:6]}/{RID_A1[6:]}.json"
                ),
                "json_size": "512",
                "token_count": "300",
                "queue_status": "done",
                "queue_retry_count": "2",
                "queue_error_msg": "internal trace admin@example.gov.tw",
                "author": "資源承辦人",
            }
        ]

    return {
        "success": True,
        "payload": {
            "pid": pid,
            "title": title,
            "description": description,
            "org_name": "測試機關",
            "gov_type": "CENTRAL",
            "license_id": license_id,
            "license_name": license_name,
            "all_size": all_size,
            "all_token_count": all_token_count,
            "created": "2026-06-23 11:11:27",
            "changed": changed,
            "metadata_changed": metadata_changed,
            "url": url or f"https://example.gov.tw/dataset/{pid}",
            "author": "測試承辦人",
            "author_email": "secret@example.gov.tw",
            "author_phone": "02-2345-0000",
            "maintainer": "測試維護者",
            "maintainer_email": "maint@example.gov.tw",
            "notes": "內部備註 0900-111-222",
            "extras": extras,
            "resources": resources,
        },
    }


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += max(0.0, seconds)


def _make_client(
    handler: Any,
) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={"User-Agent": catalog.USER_AGENT},
    )


def _pid_from_index(i: int) -> str:
    return f"00000000-0000-4000-8000-{i:012d}"


def test_parse_php_datetime_variants() -> None:
    taipei = {
        "date": "2026-06-23 11:11:27.000000",
        "timezone_type": 3,
        "timezone": "Asia/Taipei",
    }
    assert catalog.parse_php_datetime(taipei) == "2026-06-23T03:11:27Z"

    offset_dt = {
        "date": "2026-06-23 11:11:27.000000",
        "timezone_type": 1,
        "timezone": "+08:00",
    }
    assert catalog.parse_php_datetime(offset_dt) == "2026-06-23T03:11:27Z"

    assert catalog.parse_php_datetime("2026-12-01T10:00:00Z") == "2026-12-01T10:00:00Z"
    assert catalog.parse_php_datetime("2026-12-01 10:00:00") == "2026-12-01T02:00:00Z"
    assert catalog.parse_php_datetime(None) is None
    assert catalog.parse_php_datetime("") is None

    with pytest.raises(catalog.CatalogParseError):
        catalog.parse_php_datetime({"date": "not-a-date", "timezone_type": 3, "timezone": "UTC"})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0 B", 0),
        ("512 B", 512),
        ("1 KB", 1024),
        ("1.5 KB", 1536),
        ("0.16 KB", 164),
        ("2 MB", 2 * 1024**2),
        ("1.5 GB", int(1.5 * 1024**3)),
        ("1,024 KB", 1024 * 1024),
        ("1 TB", 1024**4),
        (2048, 2048),
        (None, None),
        ("", None),
    ],
)
def test_parse_size_to_bytes(raw: Any, expected: int | None) -> None:
    assert catalog.parse_size_to_bytes(raw) == expected


def test_parse_size_to_bytes_rejects_invalid() -> None:
    with pytest.raises(catalog.CatalogParseError):
        catalog.parse_size_to_bytes("approx 3 bananas")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (42, 42),
        ("42", 42),
        (" 1,234 ", 1234),
        ("500.0", 500),
        (0, 0),
        (None, None),
        ("", None),
        (True, None),
        ("bad-int", None),
        ("12.5", None),
    ],
)
def test_coerce_optional_int(raw: Any, expected: int | None) -> None:
    assert catalog.coerce_optional_int(raw) == expected


def test_extract_resource_key() -> None:
    assert catalog.extract_resource_key(RID_A1) == "a" * 30
    assert len(catalog.extract_resource_key(RID_A1) or "") == 30
    assert catalog.extract_resource_key("short") is None
    assert catalog.extract_resource_key(None) is None


def test_export_parse_records_sha256_and_redacts_pii() -> None:
    rows = [
        _export_row(
            PID_A,
            title="資料集 聯絡 test@example.gov.tw",
            description="請撥 0912-345-678 或洽 (02)2345-6789",
            keywords="空氣,admin@example.gov.tw",
            org_name="環境部 02-2345-9999",
        ),
        _export_row(PID_A, title="重複筆應去重"),
        _export_row(PID_B, size="2.0 MB", od_type="N"),
    ]
    raw_bytes = json.dumps(rows, ensure_ascii=False).encode("utf-8")
    expected_sha = hashlib.sha256(raw_bytes).hexdigest()

    export_sha, count, parsed = catalog.parse_export_bytes(raw_bytes)
    assert export_sha == expected_sha
    assert count == 2
    assert set(parsed) == {PID_A, PID_B}
    assert parsed[PID_A]["export_size_bytes"] == 1536
    assert parsed[PID_A]["export_created_at"] == "2026-06-23T03:11:27Z"
    assert "[REDACTED_EMAIL]" in parsed[PID_A]["title"]
    assert "[REDACTED_PHONE]" in parsed[PID_A]["description"]
    assert parsed[PID_B]["export_size_bytes"] == 2 * 1024**2
    scan_public_record_for_pii(parsed)


def test_export_parse_rejects_non_list_or_empty() -> None:
    with pytest.raises(catalog.CatalogParseError):
        catalog.parse_export_bytes(b'{"not": "a list"}')
    with pytest.raises(catalog.CatalogParseError):
        catalog.parse_export_bytes(b"[]")


def test_sync_catalog_resume_dirty_types_and_pii_isolation(tmp_path: Path) -> None:
    state_dir = tmp_path / "catalog"
    export_rows = [_export_row(PID_A), _export_row(PID_B), _export_row(PID_C)]
    requested_info_pids: list[str] = []
    seen_user_agents: list[str] = []
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        seen_user_agents.append(request.headers.get("User-Agent", ""))
        if request.url.path.endswith("/dataset.search.export"):
            return httpx.Response(200, json=export_rows)
        if request.url.path.endswith("/dataset.info"):
            pid = request.url.params["id"]
            requested_info_pids.append(pid)
            if pid == PID_A:
                return httpx.Response(200, json=_detail_payload(pid, extras_as_dict=False))
            if pid == PID_B:
                return httpx.Response(
                    200,
                    json=_detail_payload(
                        pid,
                        extras_as_dict=True,
                        license_id=TAIC_ID,
                        license_name="臺灣主權AI訓練語料授權條款-第1版",
                        od_type="N",
                        resources=[
                            {
                                "rid": RID_B1,
                                "name": "B1",
                                "file_format": "CSV",
                                "size": 2048,
                                "hash": HASH_2,
                                "json_path": (
                                    f"resources_json_revision/{RID_B1[0:3]}/"
                                    f"{RID_B1[3:6]}/{RID_B1[6:]}.json"
                                ),
                                "json_size": 1024,
                                "token_count": 500,
                                "queue_status": "pending",
                                "queue_retry_count": 0,
                            }
                        ],
                    ),
                )
            if pid == PID_C:
                return httpx.Response(
                    200,
                    json=_detail_payload(
                        pid,
                        resources=[
                            {
                                "rid": RID_C1,
                                "name": "C1",
                                "file_format": "CSV",
                                "size": "100",
                                "hash": HASH_3,
                                "json_size": "50",
                                "token_count": "25",
                                "queue_status": "done",
                                "queue_retry_count": "1",
                            }
                        ],
                    ),
                )
        return httpx.Response(404)

    # Batch 1: cap at 2 info requests
    with _make_client(handler) as client:
        res1 = catalog.sync_catalog(
            state_dir=state_dir,
            rate_limit=1.0,
            max_requests=2,
            client=client,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
            checkpoint_every=1,
        )
    assert res1["info_requests_made"] == 2
    assert res1["detail_fetched_count"] == 2
    assert res1["detail_pending_count"] == 1
    assert res1["local_lag"] is None
    assert all(ua == catalog.USER_AGENT for ua in seen_user_agents)
    # Rate limiter enforced >= 1.0s spacing between requests
    assert all(s >= 1.0 for s in clock.sleeps)
    assert len(clock.sleeps) >= 2

    # Batch 2: resume; must NOT re-fetch PID_A or PID_B
    requested_info_pids.clear()
    with _make_client(handler) as client:
        res2 = catalog.sync_catalog(
            state_dir=state_dir,
            rate_limit=1.0,
            max_requests=5,
            client=client,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    assert requested_info_pids == [PID_C]
    assert res2["info_requests_made"] == 1
    assert res2["detail_fetched_count"] == 3
    assert res2["detail_pending_count"] == 0

    # Batch 3: unchanged catalog makes 0 dataset.info requests
    requested_info_pids.clear()
    with _make_client(handler) as client:
        res3 = catalog.sync_catalog(
            state_dir=state_dir,
            rate_limit=1.0,
            max_requests=5,
            client=client,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    assert requested_info_pids == []
    assert res3["info_requests_made"] == 0

    datasets = json.loads((state_dir / "datasets.json").read_text(encoding="utf-8"))
    resources = json.loads((state_dir / "resources.json").read_text(encoding="utf-8"))
    by_pid = {d["pid"]: d for d in datasets}
    by_rid = {r["rid"]: r for r in resources}

    assert by_pid[PID_A]["official_all_token_count"] == 300
    assert by_pid[PID_A]["license_category"] == "ogdl-1.0"
    assert by_pid[PID_A]["allow_public"] is True
    assert by_pid[PID_B]["license_category"] == "taic-sovereign-only"
    assert by_pid[PID_B]["allow_public"] is False

    assert by_rid[RID_A1]["resource_key"] == RID_A1[6:]
    assert by_rid[RID_A1]["official_token_count"] == 300
    assert by_rid[RID_A1]["json_size"] == 512
    assert by_rid[RID_A1]["queue_retry_count"] == 2
    assert by_rid[RID_A1]["queue_status"] == "done"
    assert by_rid[RID_A1]["hash"] == HASH_1

    # Verify zero raw PII or forbidden keys anywhere on disk
    for path in state_dir.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        for leaked in (
            "secret@example.gov.tw",
            "officer@example.gov.tw",
            "admin@example.gov.tw",
            "0912-345-678",
            "02-2345-0000",
            "0900-111-222",
            "A123456789",
            "author_email",
            "queue_error_msg",
            "maintainer_email",
        ):
            assert leaked not in text
        scan_public_record_for_pii(json.loads(text))


def test_sync_catalog_error_isolation_and_retry_backoff(tmp_path: Path) -> None:
    state_dir = tmp_path / "catalog"
    export_rows = [_export_row(PID_A), _export_row(PID_B), _export_row(PID_C)]
    attempts: dict[str, int] = {}
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/dataset.search.export"):
            return httpx.Response(200, json=export_rows)
        pid = request.url.params["id"]
        attempts[pid] = attempts.get(pid, 0) + 1
        if pid == PID_A:
            if attempts[pid] == 1:
                return httpx.Response(429, headers={"Retry-After": "3"})
            return httpx.Response(200, json=_detail_payload(pid))
        if pid == PID_B:
            # Always fails with 500 -> recorded as error, kept in denominator
            return httpx.Response(500, text="server error")
        if pid == PID_C:
            # PII leak inside unredacted allowed field -> fail closed per-record
            return httpx.Response(
                200,
                json=_detail_payload(
                    pid, url="https://example.gov.tw/dataset?email=leak@example.gov.tw"
                ),
            )
        return httpx.Response(404)

    with _make_client(handler) as client:
        res = catalog.sync_catalog(
            state_dir=state_dir,
            rate_limit=1.0,
            max_retries=2,
            backoff_base_seconds=1.0,
            client=client,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )

    assert attempts[PID_A] == 2
    assert attempts[PID_B] == 3  # initial + 2 retries
    assert 3.0 in clock.sleeps
    assert res["detail_fetched_count"] == 1
    assert res["detail_error_count"] == 2
    assert res["export_record_count"] == 3

    datasets = {
        d["pid"]: d for d in json.loads((state_dir / "datasets.json").read_text(encoding="utf-8"))
    }
    assert datasets[PID_A]["detail_fetch_status"] == "ok"
    assert datasets[PID_B]["detail_fetch_status"] == "error"
    assert datasets[PID_B]["detail_fetch_error"] == "http_500"
    assert datasets[PID_C]["detail_fetch_status"] == "error"
    assert datasets[PID_C]["detail_fetch_error"] == "pii_scan_failed"
    assert "leak@example.gov.tw" not in (state_dir / "datasets.json").read_text(encoding="utf-8")


def test_circuit_breaker_aborts_without_overwriting_and_allows_exact_10pct(tmp_path: Path) -> None:
    state_dir = tmp_path / "catalog"
    pids_10 = [_pid_from_index(i) for i in range(10)]
    current_rows = [_export_row(pid) for pid in pids_10]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/dataset.search.export"):
            return httpx.Response(200, json=current_rows)
        pid = request.url.params["id"]
        return httpx.Response(
            200,
            json=_detail_payload(pid, resources=[]),
        )

    with _make_client(handler) as client:
        catalog.sync_catalog(
            state_dir=state_dir,
            rate_limit=1.0,
            max_requests=0,
            client=client,
            monotonic=_FakeClock().monotonic,
            sleep=_FakeClock().sleep,
        )

    snapshot_before = {p.name: p.read_bytes() for p in state_dir.iterdir() if p.is_file()}

    # Drop 10 -> 8 (20% drop, > 10%) MUST abort and keep every file untouched
    current_rows = [_export_row(pid) for pid in pids_10[:8]]
    with _make_client(handler) as client, pytest.raises(catalog.CircuitBreakerError):
        catalog.sync_catalog(
            state_dir=state_dir,
            rate_limit=1.0,
            max_requests=0,
            client=client,
            monotonic=_FakeClock().monotonic,
            sleep=_FakeClock().sleep,
        )

    snapshot_after = {p.name: p.read_bytes() for p in state_dir.iterdir() if p.is_file()}
    assert snapshot_after == snapshot_before

    # Drop 10 -> 9 (exact 10% drop, NOT > 10%) MUST succeed
    current_rows = [_export_row(pid) for pid in pids_10[:9]]
    with _make_client(handler) as client:
        res = catalog.sync_catalog(
            state_dir=state_dir,
            rate_limit=1.0,
            max_requests=0,
            client=client,
            monotonic=_FakeClock().monotonic,
            sleep=_FakeClock().sleep,
        )
    assert res["export_record_count"] == 9


def test_cross_snapshot_diff_superseded_and_local_manifest_lag(tmp_path: Path) -> None:
    state_dir = tmp_path / "catalog"
    export_v1 = [
        _export_row(PID_A, modified="2026-12-01 10:00:00"),
        _export_row(PID_B, modified="2026-12-01 10:00:00"),
    ]
    details_v1 = {
        PID_A: _detail_payload(
            PID_A,
            resources=[
                {
                    "rid": RID_A1,
                    "name": "old-a1",
                    "file_format": "JSON",
                    "size": 100,
                    "hash": HASH_1,
                    "json_size": 50,
                    "token_count": 200,
                    "queue_status": "done",
                    "queue_retry_count": 0,
                }
            ],
        ),
        PID_B: _detail_payload(
            PID_B,
            resources=[
                {
                    "rid": RID_B1,
                    "name": "b1",
                    "file_format": "JSON",
                    "size": 100,
                    "hash": HASH_2,
                    "json_size": 50,
                    "token_count": 300,
                    "queue_status": "done",
                    "queue_retry_count": 0,
                }
            ],
        ),
    }

    current_export = export_v1
    current_details = details_v1

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/dataset.search.export"):
            return httpx.Response(200, json=current_export)
        return httpx.Response(200, json=current_details[request.url.params["id"]])

    # Snapshot 1: establish baseline
    with _make_client(handler) as client:
        catalog.sync_catalog(
            state_dir=state_dir,
            rate_limit=1.0,
            client=client,
            monotonic=_FakeClock().monotonic,
            sleep=_FakeClock().sleep,
        )

    # Snapshot 2:
    # - PID_A: license changed AND RID_A1 replaced by RID_A2 with identical HASH_1 (superseded)
    # - PID_B: metadata updated AND RID_B1 content_changed (hash HASH_2 -> HASH_3, token 300 -> 600)
    # - PID_C: added with RID_C1 (token 200)
    # Note: keep 2/2? 2 -> 3 has no drop, let's test removed separately below or keep >= 90%.
    export_v2 = [
        _export_row(
            PID_A,
            license_name="臺灣主權AI訓練語料授權條款-第1版",
            od_type="N",
            modified="2026-12-02 10:00:00",
        ),
        _export_row(PID_B, modified="2026-12-02 11:00:00", size="2.0 KB"),
        _export_row(PID_C, modified="2026-12-02 12:00:00"),
    ]
    details_v2 = {
        PID_A: _detail_payload(
            PID_A,
            license_id=TAIC_ID,
            license_name="臺灣主權AI訓練語料授權條款-第1版",
            od_type="N",
            changed="2026-12-02 10:00:00",
            metadata_changed="2026-12-02 10:00:00",
            resources=[
                {
                    "rid": RID_A2,
                    "name": "new-a2",
                    "file_format": "JSON",
                    "size": 100,
                    "hash": HASH_1,  # same hash as removed RID_A1 -> superseded!
                    "json_size": 50,
                    "token_count": 200,
                    "queue_status": "done",
                    "queue_retry_count": 0,
                }
            ],
        ),
        PID_B: _detail_payload(
            PID_B,
            changed="2026-12-02 11:00:00",
            metadata_changed="2026-12-02 11:00:00",
            all_size=2048,
            all_token_count=600,
            resources=[
                {
                    "rid": RID_B1,
                    "name": "b1-v2",
                    "file_format": "JSON",
                    "size": 200,
                    "hash": HASH_3,
                    "json_size": 90,
                    "token_count": 600,
                    "queue_status": "done",
                    "queue_retry_count": 0,
                }
            ],
        ),
        PID_C: _detail_payload(
            PID_C,
            resources=[
                {
                    "rid": RID_C1,
                    "name": "c1",
                    "file_format": "JSON",
                    "size": 100,
                    "hash": "4" * 40,
                    "json_size": 40,
                    "token_count": 200,
                    "queue_status": "done",
                    "queue_retry_count": 0,
                }
            ],
        ),
    }
    current_export = export_v2
    current_details = details_v2

    # Local manifest (TAI-691 format: ID + hash only, no content):
    # - Has old RID_A1[6:] (superseded by RID_A2!)
    # - Has RID_B1[6:] with stale HASH_2 (hash mismatch against HASH_3)
    # - Missing RID_C1[6:] (200 tokens) and RID_A2[6:] (200 tokens)
    # - Has an unknown removed resource key "f" * 30 (removed from official site)
    manifest_path = tmp_path / "local-manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "files": [
                    {"resource_key": RID_A1[6:], "hash": HASH_1},
                    {"resource_key": RID_B1[6:], "hash": HASH_2},
                    {"resource_key": "f" * 30, "hash": "9" * 40},
                ]
            }
        ),
        encoding="utf-8",
    )

    with _make_client(handler) as client:
        res = catalog.sync_catalog(
            state_dir=state_dir,
            rate_limit=1.0,
            local_manifest=manifest_path,
            client=client,
            monotonic=_FakeClock().monotonic,
            sleep=_FakeClock().sleep,
        )

    diff = json.loads((state_dir / "diff.json").read_text(encoding="utf-8"))
    assert diff["is_initial_snapshot"] is False
    assert [row["pid"] for row in diff["datasets"]["added"]] == [PID_C]
    assert diff["datasets"]["removed"] == []
    assert [row["pid"] for row in diff["datasets"]["license_changed"]] == [PID_A]
    updated_pids = {row["pid"] for row in diff["datasets"]["metadata_updated"]}
    assert {PID_A, PID_B}.issubset(updated_pids)

    assert [row["rid"] for row in diff["resources"]["added"]] == sorted([RID_A2, RID_C1])
    assert len(diff["resources"]["removed"]) == 1
    assert diff["resources"]["removed"][0]["rid"] == RID_A1
    assert diff["resources"]["removed"][0]["superseded_by_rid"] == RID_A2
    assert [row["rid"] for row in diff["resources"]["content_changed"]] == [RID_B1]
    assert diff["superseded"] == [
        {
            "old_rid": RID_A1,
            "old_resource_key": RID_A1[6:],
            "old_pid": PID_A,
            "superseded_by_rid": RID_A2,
            "superseded_by_resource_key": RID_A2[6:],
            "new_pid": PID_A,
            "hash": HASH_1,
            "same_dataset": True,
        }
    ]

    lag = res["local_lag"]
    assert lag is not None
    assert lag["catalog_resources_total"] == 3
    assert lag["catalog_official_tokens_total"] == 1000
    assert lag["local_files_total"] == 3
    assert lag["matched_files_count"] == 1
    assert lag["hash_mismatches_count"] == 1
    assert lag["missing_files_count"] == 2
    assert lag["missing_official_token_count"] == 400
    assert lag["missing_official_token_ratio"] == pytest.approx(0.4)
    assert lag["local_only_files_count"] == 2
    assert lag["local_superseded_count"] == 1
    assert lag["local_removed_count"] == 1
    assert lag["detail_fetch_pending_datasets"] == 0
    assert len(lag["local_manifest_sha256"]) == 64


def test_dataset_removed_diff_within_circuit_breaker() -> None:
    pids = [_pid_from_index(i) for i in range(11)]
    prev_ds = {
        pid: {
            "pid": pid,
            "title": "t",
            "description": "",
            "org_name": "org",
            "export_license_name": "政府資料開放授權條款",
            "export_od_type": "Y",
            "export_size_bytes": 100,
            "export_modified_at": "2026-12-01T00:00:00Z",
            "license_category": "ogdl-1.0",
            "allow_public": True,
        }
        for pid in pids
    }
    curr_ds = {pid: row for pid, row in prev_ds.items() if pid != pids[-1]}
    prev_res = {f"r{i:035d}": {"rid": f"r{i:035d}", "pid": pids[i], "hash": HASH_1} for i in (10,)}
    diff = catalog.compute_snapshot_diff(
        prev_datasets=prev_ds,
        curr_datasets=curr_ds,
        prev_resources=prev_res,
        curr_resources={},
    )
    assert [row["pid"] for row in diff["datasets"]["removed"]] == [pids[-1]]
    assert len(diff["resources"]["removed"]) == 1


def test_cli_sync_catalog_help_and_rate_limit_validation(tmp_path: Path) -> None:
    help_res = runner.invoke(app, ["bronze", "sync-catalog", "--help"])
    assert help_res.exit_code == 0
    assert "--rate-limit" in help_res.output
    assert "--max-requests" in help_res.output
    assert "--local-manifest" in help_res.output
    assert "--state-dir" in help_res.output

    too_fast = runner.invoke(
        app,
        ["bronze", "sync-catalog", "--rate-limit", "1.5", "--state-dir", str(tmp_path)],
    )
    assert too_fast.exit_code != 0

    zero_rate = runner.invoke(
        app,
        ["bronze", "sync-catalog", "--rate-limit", "0", "--state-dir", str(tmp_path)],
    )
    assert zero_rate.exit_code != 0


def test_cli_sync_catalog_circuit_breaker_returns_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "catalog"
    pids = [_pid_from_index(i) for i in range(10)]
    state_rows = [_export_row(pid) for pid in pids]

    def fake_create_client(*, timeout: float = 60.0) -> httpx.Client:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=state_rows)

        return _make_client(handler)

    monkeypatch.setattr(catalog, "create_http_client", fake_create_client)

    ok_res = runner.invoke(
        app,
        [
            "bronze",
            "sync-catalog",
            "--rate-limit",
            "1.0",
            "--max-requests",
            "0",
            "--state-dir",
            str(state_dir),
            "--json-summary",
        ],
    )
    assert ok_res.exit_code == 0
    summary = json.loads(ok_res.output)
    assert summary["export_record_count"] == 10
    assert summary["local_lag"] is None

    # Drop 10 -> 7 trips circuit breaker and exits non-zero
    state_rows = [_export_row(pid) for pid in pids[:7]]
    before = (state_dir / "state.json").read_bytes()
    cb_res = runner.invoke(
        app,
        [
            "bronze",
            "sync-catalog",
            "--rate-limit",
            "1.0",
            "--max-requests",
            "0",
            "--state-dir",
            str(state_dir),
        ],
    )
    assert cb_res.exit_code == 2
    assert (state_dir / "state.json").read_bytes() == before


def test_load_local_manifest_supports_gzip_and_matches_plain_sha(tmp_path: Path) -> None:
    payload = {
        "schema_version": 1,
        "hash_algorithm": "sha256",
        "files": [
            {
                "resource_key": RID_A1[6:],
                "file_sha256": "a" * 64,
                "content_sha256": "b" * 64,
                "file_size_bytes": 123,
                "parse_status": "ok",
            }
        ],
    }
    raw_bytes = json.dumps(payload).encode("utf-8")
    plain_path = tmp_path / "manifest.json"
    gz_path = tmp_path / "manifest.json.gz"
    plain_path.write_bytes(raw_bytes)
    gz_path.write_bytes(gzip.compress(raw_bytes))

    plain_sha, plain_entries = catalog._load_local_manifest(plain_path)
    gz_sha, gz_entries = catalog._load_local_manifest(gz_path)
    assert gz_sha == plain_sha
    assert gz_entries == plain_entries
    # Honest boundary: SHA-256 manifest entries are NOT coerced into SHA-1 catalog hash slot.
    assert gz_entries[RID_A1[6:]] is None

    # Magic-byte detection even without .gz suffix
    no_suffix = tmp_path / "manifest.bin"
    no_suffix.write_bytes(gzip.compress(raw_bytes))
    bin_sha, bin_entries = catalog._load_local_manifest(no_suffix)
    assert bin_sha == plain_sha
    assert bin_entries == plain_entries

    bad_gz = tmp_path / "corrupt.json.gz"
    bad_gz.write_bytes(b"\x1f\x8bnot-valid-gzip")
    with pytest.raises(catalog.CatalogParseError, match="gzip"):
        catalog._load_local_manifest(bad_gz)
