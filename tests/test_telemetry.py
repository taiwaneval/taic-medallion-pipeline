"""Offline tests for historical backfill, 3 public Parquet tables, and telemetry.json (TAI-690)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from typer.testing import CliRunner

from taic_pipe.cli import app
from taic_pipe.gold import telemetry
from taic_pipe.pii import PiiLeakError, scan_public_record_for_pii

runner = CliRunner()

OGDL_ID = "84e91e83-6ac4-4d45-bf11-ad95bc1e0815"
TAIC_ID = "151885af-9431-477d-8d0f-e4391c31606c"
CC_BY_ID = "84e2d4c3-c528-4405-94c4-0a5b042d852a"
ODC_BY_ID = "a5eb7c67-69c9-42e7-a130-abe585c7d6e4"
ODC_ODBL_ID = "c1e2f3a4-b5d6-7e8f-9a0b-c1d2e3f4a5b6"
PDDL_ID = "2c0d7b94-6a69-40b6-a3a3-5aa50811395a"

PID_PERSIST_OGDL = "00000000-0000-4000-8000-000000000001"
PID_REMOVED_JUL = "00000000-0000-4000-8000-000000000002"
PID_ADDED_OCT_OGDL = "00000000-0000-4000-8000-000000000003"
PID_TAIC_OLD = "00000000-0000-4000-8000-000000000004"
PID_ADDED_DEC_TAIC = "00000000-0000-4000-8000-000000000005"
PID_REMOVED_OCT_OGDL = "00000000-0000-4000-8000-000000000006"
PID_LIC_CHANGED = "00000000-0000-4000-8000-000000000007"
PID_ERROR_404 = "00000000-0000-4000-8000-000000000008"
PID_CC_BY = "00000000-0000-4000-8000-000000000009"
PID_ADDED_OCT_PDDL = "00000000-0000-4000-8000-000000000010"

RID_KEEP = "aaa11101-1111-4111-8111-111111111111"
RID_CONTENT_MOD = "aaa11102-2222-4222-8222-222222222222"
RID_OLD_SUPERSEDED = "aaa11103-3333-4333-8333-333333333333"
RID_NEW_SUPERSEDING = "bbb22204-4444-4444-8444-444444444444"
RID_REMOVED = "ccc33305-5555-4555-8555-555555555555"
RID_ADDED = "ddd44406-6666-4666-8666-666666666666"
RID_ERROR_FREE_404_UNUSED = "eee55507-7777-4777-8777-777777777777"

HASH_KEEP = "1" * 40
HASH_MOD_OLD = "2" * 40
HASH_MOD_NEW = "3" * 40
HASH_SUPERSEDED = "4" * 40
HASH_REMOVED = "5" * 40
HASH_ADDED = "6" * 40


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_fixture_inputs(
    tmp_path: Path,
    *,
    local_lag: dict[str, Any] | None = None,
    include_prev_bronze: bool = False,
    oct_pii_email: str | None = None,
) -> dict[str, Path]:
    jul_census = _write_json(
        tmp_path / "jul" / "census-aggregates.json",
        {
            "retrieved_at": "2026-07-26T05:59:26+00:00",
            "datasets_collected": 4,
            "licences": [
                {
                    "license_id": OGDL_ID,
                    "license_name": "政府資料開放授權條款",
                    "datasets": 2,
                    "bytes": 3000,
                    "od_type": {"Y": 2},
                },
                {
                    "license_id": ODC_BY_ID,
                    "license_name": "開放資料共享授權-姓名標示",
                    "datasets": 1,
                    "bytes": 500,
                    "od_type": {"N": 1},
                },
                {
                    "license_id": TAIC_ID,
                    "license_name": "臺灣主權AI訓練語料授權條款-第1版",
                    "datasets": 1,
                    "bytes": 4000,
                    "od_type": {"N": 1},
                },
            ],
            "facets": {
                "gov_type": {"CENTRAL": 3, "LOCAL": 1},
                "od_type": {"Y": 2, "N": 2},
            },
        },
    )

    # Partial candidate subset: covers OGDL (2) and ODC-BY (1), omits TAIC (1).
    jul_candidates = _write_json(
        tmp_path / "jul" / "candidate-sources.json",
        {
            "retrieved_at": "2026-07-26T06:19:16+00:00",
            "requested": 3,
            "failed_pids": [],
            "candidates": [
                {
                    "pid": PID_PERSIST_OGDL,
                    "title": "環境監測開放資料",
                    "org_name": "環境部",
                    "gov_type": "CENTRAL",
                    "license_id": OGDL_ID,
                    "license_name": "政府資料開放授權條款",
                    "od_type": "Y",
                    "all_size": 1000,
                    "all_token_count": 100,
                    "resource_count": 1,
                    "created": "2026-05-01 09:00:00",
                    "changed": "2026-05-02 10:00:00",
                    "metadata_changed": "2026-05-02 09:30:00",
                },
                {
                    "pid": PID_REMOVED_OCT_OGDL,
                    "title": "舊開放資料集",
                    "org_name": "交通部",
                    "gov_type": "CENTRAL",
                    "license_id": OGDL_ID,
                    "license_name": "政府資料開放授權條款",
                    "od_type": "Y",
                    "all_size": 2000,
                    "all_token_count": 200,
                    "resource_count": 2,
                    "created": "2026-05-10 09:00:00",
                    "changed": "2026-05-10 10:00:00",
                    "metadata_changed": "2026-05-10 09:30:00",
                },
                {
                    "pid": PID_REMOVED_JUL,
                    "title": "七月後下架資料集",
                    "org_name": "嘉義市政府文化局",
                    "gov_type": "LOCAL",
                    "license_id": ODC_BY_ID,
                    "license_name": "開放資料共享授權-姓名標示",
                    "od_type": "N",
                    "all_size": 500,
                    "all_token_count": 50,
                    "resource_count": 1,
                    "created": "2026-05-13 14:30:45",
                    "changed": "2026-05-13 14:35:00",
                    "metadata_changed": "2026-05-13 14:32:00",
                },
            ],
        },
    )

    desc_suffix = f" 聯絡 {oct_pii_email}" if oct_pii_email else ""
    oct_catalog = _write_json(
        tmp_path / "oct" / "taic-catalog-full.json",
        {
            "success": True,
            "code": 200,
            "s_message": "",
            "payload": {
                "total": 7,
                "records": [
                    {
                        "pid": PID_PERSIST_OGDL,
                        "title": "環境監測開放資料",
                        "description": "空氣品質資料集",
                        "org_name": "環境部",
                        "gov_type": "CENTRAL",
                        "license_id": OGDL_ID,
                        "license_name": "政府資料開放授權條款",
                        "od_type": "Y",
                        "all_size": 1000,
                        "created": "2026-05-01 09:00:00",
                        "changed": "2026-05-02 10:00:00",
                        "metadata_changed": "2026-05-02 09:30:00",
                    },
                    {
                        "pid": PID_REMOVED_OCT_OGDL,
                        "title": "舊開放資料集",
                        "description": "十月後下架",
                        "org_name": "交通部",
                        "gov_type": "CENTRAL",
                        "license_id": OGDL_ID,
                        "license_name": "政府資料開放授權條款",
                        "od_type": "Y",
                        "all_size": 2000,
                        "created": "2026-05-10 09:00:00",
                        "changed": "2026-05-10 10:00:00",
                        "metadata_changed": "2026-05-10 09:30:00",
                    },
                    {
                        "pid": PID_ADDED_OCT_OGDL,
                        "title": "八月新增開放資料",
                        "description": "新增開放資料集",
                        "org_name": "環境部",
                        "gov_type": "CENTRAL",
                        "license_id": OGDL_ID,
                        "license_name": "政府資料開放授權條款",
                        "od_type": "Y",
                        "all_size": 1500,
                        "created": "2026-08-01 12:00:00",
                        "changed": "2026-08-01 12:00:00",
                        "metadata_changed": "2026-08-01 12:00:00",
                    },
                    {
                        # Uncovered license in jul -> must NOT emit dataset_added in jul->oct!
                        "pid": PID_TAIC_OLD,
                        "title": "主權語料舊資料",
                        "description": f"不含於七月 candidate 檔{desc_suffix}",
                        "org_name": "文化部",
                        "gov_type": "CENTRAL",
                        "license_id": TAIC_ID,
                        "license_name": "臺灣主權AI訓練語料授權條款-第1版",
                        "od_type": "N",
                        "all_size": 4000,
                        "created": "2026-04-01 10:00:00",
                        "changed": "2026-04-01 10:00:00",
                        "metadata_changed": "2026-04-01 10:00:00",
                    },
                    {
                        "pid": PID_LIC_CHANGED,
                        "title": "授權變更測試集",
                        "description": "原本是主權授權",
                        "org_name": "文化部",
                        "gov_type": "CENTRAL",
                        "license_id": TAIC_ID,
                        "license_name": "臺灣主權AI訓練語料授權條款-第1版",
                        "od_type": "N",
                        "all_size": 600,
                        "created": "2026-09-01 10:00:00",
                        "changed": "2026-09-01 10:00:00",
                        "metadata_changed": "2026-09-01 10:00:00",
                    },
                    {
                        # Exists in oct with all_size=700, becomes http_404 in dec.
                        "pid": PID_ERROR_404,
                        "title": "十二月回報 404 的資料集",
                        "description": "仍應留在分母",
                        "org_name": "新竹市消防局",
                        "gov_type": "LOCAL",
                        "license_id": TAIC_ID,
                        "license_name": "臺灣主權AI訓練語料授權條款-第1版",
                        "od_type": "N",
                        "all_size": 700,
                        "created": "2026-06-22 13:30:39",
                        "changed": "2026-06-23 11:11:27",
                        "metadata_changed": "2026-06-22 13:37:42",
                    },
                    {
                        # New license_id absent from jul census (PDDL -> odc-other)
                        "pid": PID_ADDED_OCT_PDDL,
                        "title": "公眾領域貢獻資料集",
                        "description": "十月出現的新授權識別碼",
                        "org_name": "外交部領事事務局",
                        "gov_type": "CENTRAL",
                        "license_id": PDDL_ID,
                        "license_name": "開放資料共享授權-公眾領域貢獻",
                        "od_type": "N",
                        "all_size": 300,
                        "created": "2025-10-22 09:41:02",
                        "changed": "2026-08-10 09:41:02",
                        "metadata_changed": "2026-08-10 09:41:02",
                    },
                ],
                "aggregations": {},
            },
        },
    )

    # Latest bronze catalog (2026-12-25)
    # Timestamps are UTC ISO-8601 matching oct's Asia/Taipei timestamps for unchanged items.
    bronze_dir = tmp_path / "bronze"
    bronze_datasets: list[dict[str, Any]] = [
        {
            "pid": PID_PERSIST_OGDL,
            "title": "環境監測開放資料",
            "description": "空氣品質資料集",
            "keywords": "環境;空氣",
            "org_name": "環境部",
            "gov_type": "CENTRAL",
            "license_id": OGDL_ID,
            "license_name": "政府資料開放授權條款",
            "license_effective_date": "permanent",
            "od_type": "Y",
            "export_license_name": "政府資料開放授權條款+臺灣主權AI訓練資料授權條款-第1版",
            "export_od_type": "Y",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "application_tag": None,
            "language_tag": ["正體中文"],
            "textual_tag": "政府出版品",
            "release_year_start": ["2026"],
            "release_year_end": ["2026"],
            "coverage_temporal_start": "",
            "coverage_temporal_end": "",
            "coverage_spatial": "",
            "export_size_raw": "0.98 KB",
            "export_size_bytes": 1000,
            "all_size": 1000,
            "official_all_token_count": 1000,
            "resource_count": 2,
            "created": "2026-05-01T01:00:00Z",
            "changed": "2026-05-02T02:00:00Z",
            "metadata_changed": "2026-05-02T01:30:00Z",
            "export_created_at": "2026-05-02T02:00:00Z",
            "export_modified_at": "2026-05-02T01:30:00Z",
            "detail_fetch_status": "ok",
            "detail_fetch_error": None,
            "detail_fetched_at": "2026-12-25T10:00:00Z",
            "url": None,
        },
        {
            "pid": PID_ADDED_OCT_OGDL,
            "title": "八月新增開放資料",
            "description": "新增開放資料集",
            "keywords": "開放",
            "org_name": "環境部",
            "gov_type": "CENTRAL",
            "license_id": OGDL_ID,
            "license_name": "政府資料開放授權條款",
            "license_effective_date": "permanent",
            "od_type": "Y",
            "export_license_name": "政府資料開放授權條款",
            "export_od_type": "Y",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "application_tag": None,
            "language_tag": "正體中文",
            "textual_tag": "統計報告",
            "release_year_start": "2026",
            "release_year_end": "2026",
            "coverage_temporal_start": "",
            "coverage_temporal_end": "",
            "coverage_spatial": "",
            "export_size_raw": "1.50 KB",
            "export_size_bytes": 1536,
            "all_size": 1500,
            "official_all_token_count": 500,
            "resource_count": 1,
            "created": "2026-08-01T04:00:00Z",
            "changed": "2026-08-01T04:00:00Z",
            "metadata_changed": "2026-08-01T04:00:00Z",
            "export_created_at": "2026-08-01T04:00:00Z",
            "export_modified_at": "2026-08-01T04:00:00Z",
            "detail_fetch_status": "ok",
            "detail_fetch_error": None,
            "detail_fetched_at": "2026-12-25T10:00:00Z",
            "url": None,
        },
        {
            "pid": PID_TAIC_OLD,
            "title": "主權語料舊資料",
            "description": "十二月更新說明",
            "keywords": "文化",
            "org_name": "文化部",
            "gov_type": "CENTRAL",
            "license_id": TAIC_ID,
            "license_name": "臺灣主權AI訓練語料授權條款-第1版",
            "license_effective_date": "permanent",
            "od_type": "N",
            "export_license_name": "臺灣主權AI訓練語料授權條款-第1版",
            "export_od_type": "N",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "application_tag": None,
            "language_tag": "正體中文",
            "textual_tag": "政府出版品",
            "release_year_start": "2025",
            "release_year_end": "2026",
            "coverage_temporal_start": "",
            "coverage_temporal_end": "",
            "coverage_spatial": "",
            "export_size_raw": "4.00 KB",
            "export_size_bytes": 4096,
            "all_size": 4100,
            "official_all_token_count": 300,
            "resource_count": 1,
            "created": "2026-04-01T02:00:00Z",
            "changed": "2026-11-01T02:00:00Z",
            "metadata_changed": "2026-11-01T02:00:00Z",
            "export_created_at": "2026-11-01T02:00:00Z",
            "export_modified_at": "2026-11-01T02:00:00Z",
            "detail_fetch_status": "ok",
            "detail_fetch_error": None,
            "detail_fetched_at": "2026-12-25T10:00:00Z",
            "url": None,
        },
        {
            "pid": PID_LIC_CHANGED,
            "title": "授權變更測試集",
            "description": "十二月改為開放授權",
            "keywords": "授權",
            "org_name": "文化部",
            "gov_type": "CENTRAL",
            "license_id": OGDL_ID,
            "license_name": "政府資料開放授權條款",
            "license_effective_date": "permanent",
            "od_type": "Y",
            "export_license_name": "政府資料開放授權條款",
            "export_od_type": "Y",
            "license_category": "ogdl-1.0",
            "allow_public": True,
            "application_tag": None,
            "language_tag": "正體中文",
            "textual_tag": "政府出版品",
            "release_year_start": "2026",
            "release_year_end": "2026",
            "coverage_temporal_start": "",
            "coverage_temporal_end": "",
            "coverage_spatial": "",
            "export_size_raw": "0.59 KB",
            "export_size_bytes": 600,
            "all_size": 600,
            "official_all_token_count": 200,
            "resource_count": 1,
            "created": "2026-09-01T02:00:00Z",
            "changed": "2026-11-15T02:00:00Z",
            "metadata_changed": "2026-11-15T02:00:00Z",
            "export_created_at": "2026-11-15T02:00:00Z",
            "export_modified_at": "2026-11-15T02:00:00Z",
            "detail_fetch_status": "ok",
            "detail_fetch_error": None,
            "detail_fetched_at": "2026-12-25T10:00:00Z",
            "url": None,
        },
        {
            "pid": PID_ERROR_404,
            "title": "十二月回報 404 的資料集",
            "description": "仍應留在分母",
            "keywords": "",
            "org_name": "新竹市消防局",
            "gov_type": None,
            "license_id": None,
            "license_name": None,
            "license_effective_date": None,
            "od_type": None,
            "export_license_name": "臺灣主權AI訓練語料授權條款-第1版",
            "export_od_type": "N",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "application_tag": None,
            "language_tag": None,
            "textual_tag": None,
            "release_year_start": None,
            "release_year_end": None,
            "coverage_temporal_start": None,
            "coverage_temporal_end": None,
            "coverage_spatial": None,
            "export_size_raw": "0.68 KB",
            "export_size_bytes": 700,
            "all_size": None,
            "official_all_token_count": None,
            "resource_count": 0,
            "created": None,
            "changed": None,
            "metadata_changed": None,
            "export_created_at": "2026-06-22T05:30:39Z",
            "export_modified_at": "2026-06-22T05:37:42Z",
            "detail_fetch_status": "error",
            "detail_fetch_error": "http_404",
            "detail_fetched_at": "2026-12-25T10:00:00Z",
            "url": None,
        },
        {
            "pid": PID_ADDED_DEC_TAIC,
            "title": "十二月新增主權資料",
            "description": "新增資料集",
            "keywords": "新聞",
            "org_name": "數位發展部",
            "gov_type": "CENTRAL",
            "license_id": TAIC_ID,
            "license_name": "臺灣主權AI訓練語料授權條款-第1版",
            "license_effective_date": "permanent",
            "od_type": "N",
            "export_license_name": "臺灣主權AI訓練語料授權條款-第1版",
            "export_od_type": "N",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
            "application_tag": None,
            "language_tag": "正體中文",
            "textual_tag": "政策與施政文件",
            "release_year_start": "2026",
            "release_year_end": "2026",
            "coverage_temporal_start": "",
            "coverage_temporal_end": "",
            "coverage_spatial": "",
            "export_size_raw": "0.49 KB",
            "export_size_bytes": 500,
            "all_size": 500,
            "official_all_token_count": 150,
            "resource_count": 1,
            "created": "2026-12-01T02:00:00Z",
            "changed": "2026-12-01T02:00:00Z",
            "metadata_changed": "2026-12-01T02:00:00Z",
            "export_created_at": "2026-12-01T02:00:00Z",
            "export_modified_at": "2026-12-01T02:00:00Z",
            "detail_fetch_status": "ok",
            "detail_fetch_error": None,
            "detail_fetched_at": "2026-12-25T10:00:00Z",
            "url": None,
        },
        {
            "pid": PID_ADDED_OCT_PDDL,
            "title": "公眾領域貢獻資料集",
            "description": "十月出現的新授權識別碼",
            "keywords": "",
            "org_name": "外交部領事事務局",
            "gov_type": "CENTRAL",
            "license_id": PDDL_ID,
            "license_name": "開放資料共享授權-公眾領域貢獻",
            "license_effective_date": "permanent",
            "od_type": "N",
            "export_license_name": "開放資料共享授權-公眾領域貢獻",
            "export_od_type": "N",
            "license_category": "odc-other",
            "allow_public": False,
            "application_tag": None,
            "language_tag": "正體中文",
            "textual_tag": "法規",
            "release_year_start": "2025",
            "release_year_end": "2025",
            "coverage_temporal_start": "",
            "coverage_temporal_end": "",
            "coverage_spatial": "",
            "export_size_raw": "0.29 KB",
            "export_size_bytes": 300,
            "all_size": 300,
            "official_all_token_count": 0,
            "resource_count": 0,
            "created": "2025-10-22T01:41:02Z",
            "changed": "2026-08-10T01:41:02Z",
            "metadata_changed": "2026-08-10T01:41:02Z",
            "export_created_at": "2026-08-10T01:41:02Z",
            "export_modified_at": "2026-08-10T01:41:02Z",
            "detail_fetch_status": "ok",
            "detail_fetch_error": None,
            "detail_fetched_at": "2026-12-25T10:00:00Z",
            "url": None,
        },
    ]

    bronze_resources: list[dict[str, Any]] = [
        {
            "pid": PID_PERSIST_OGDL,
            "rid": RID_KEEP,
            "resource_key": RID_KEEP[6:],
            "name": "env-a.pdf",
            "description": "",
            "file_format": "PDF",
            "size": 600,
            "hash": HASH_KEEP,
            "json_path": f"resources_json_revision/aaa/111/{RID_KEEP[6:]}.json",
            "json_size": 300,
            "official_token_count": 600,
            "queue_status": "completed",
            "queue_retry_count": 0,
            "created": "2026-05-01T01:00:00Z",
            "changed": None,
            "metadata_changed": None,
            "last_modified": "2026-05-01T01:00:00Z",
            "url": f"/api/dataset/{PID_PERSIST_OGDL}/resource/{RID_KEEP}",
            "license_category": "ogdl-1.0",
            "allow_public": True,
        },
        {
            "pid": PID_PERSIST_OGDL,
            "rid": RID_CONTENT_MOD,
            "resource_key": RID_CONTENT_MOD[6:],
            "name": "env-b.csv",
            "description": "",
            "file_format": "CSV",
            "size": 400,
            "hash": HASH_MOD_NEW,
            "json_path": f"resources_json_revision/aaa/111/{RID_CONTENT_MOD[6:]}.json",
            "json_size": 200,
            "official_token_count": 400,
            "queue_status": "completed",
            "queue_retry_count": 0,
            "created": "2026-05-01T01:00:00Z",
            "changed": None,
            "metadata_changed": None,
            "last_modified": "2026-05-01T01:00:00Z",
            "url": f"/api/dataset/{PID_PERSIST_OGDL}/resource/{RID_CONTENT_MOD}",
            "license_category": "ogdl-1.0",
            "allow_public": True,
        },
        {
            "pid": PID_ADDED_OCT_OGDL,
            "rid": RID_NEW_SUPERSEDING,
            "resource_key": RID_NEW_SUPERSEDING[6:],
            "name": "env-c-v2.json",
            "description": "",
            "file_format": "JSON",
            "size": 1500,
            "hash": HASH_SUPERSEDED,
            "json_path": f"resources_json_revision/bbb/222/{RID_NEW_SUPERSEDING[6:]}.json",
            "json_size": 750,
            "official_token_count": 500,
            "queue_status": None,
            "queue_retry_count": None,
            "created": "2026-08-01T04:00:00Z",
            "changed": None,
            "metadata_changed": None,
            "last_modified": "2026-08-01T04:00:00Z",
            "url": f"/api/dataset/{PID_ADDED_OCT_OGDL}/resource/{RID_NEW_SUPERSEDING}",
            "license_category": "ogdl-1.0",
            "allow_public": True,
        },
        {
            "pid": PID_TAIC_OLD,
            "rid": RID_ADDED,
            "resource_key": RID_ADDED[6:],
            "name": "culture-a.pdf",
            "description": "",
            "file_format": "PDF",
            "size": 4100,
            "hash": HASH_ADDED,
            "json_path": None,
            "json_size": None,
            "official_token_count": 300,
            "queue_status": "failed",
            "queue_retry_count": 3,
            "created": "2026-04-01T02:00:00Z",
            "changed": None,
            "metadata_changed": None,
            "last_modified": "2026-04-01T02:00:00Z",
            "url": f"/api/dataset/{PID_TAIC_OLD}/resource/{RID_ADDED}",
            "license_category": "taic-sovereign-only",
            "allow_public": False,
        },
        {
            "pid": PID_LIC_CHANGED,
            "rid": "fff66608-8888-4888-8888-888888888888",
            "resource_key": "08-8888-4888-8888-888888888888",
            "name": "lic-a.pdf",
            "description": "",
            "file_format": "PDF",
            "size": 600,
            "hash": "7" * 40,
            "json_path": "resources_json_revision/fff/666/08-8888-4888-8888-888888888888.json",
            "json_size": 100,
            "official_token_count": 200,
            "queue_status": "completed",
            "queue_retry_count": 0,
            "created": "2026-09-01T02:00:00Z",
            "changed": None,
            "metadata_changed": None,
            "last_modified": "2026-09-01T02:00:00Z",
            "url": f"/api/dataset/{PID_LIC_CHANGED}/resource/fff66608-8888-4888-8888-888888888888",
            "license_category": "ogdl-1.0",
            "allow_public": True,
        },
        {
            "pid": PID_ADDED_DEC_TAIC,
            "rid": "99977709-9999-4999-8999-999999999999",
            "resource_key": "09-9999-4999-8999-999999999999",
            "name": "moda-a.odt",
            "description": "",
            "file_format": "ODT",
            "size": 500,
            "hash": "8" * 40,
            "json_path": "resources_json_revision/999/777/09-9999-4999-8999-999999999999.json",
            "json_size": 120,
            "official_token_count": 150,
            "queue_status": None,
            "queue_retry_count": None,
            "created": "2026-12-01T02:00:00Z",
            "changed": None,
            "metadata_changed": None,
            "last_modified": "2026-12-01T02:00:00Z",
            "url": (
                f"/api/dataset/{PID_ADDED_DEC_TAIC}/resource/99977709-9999-4999-8999-999999999999"
            ),
            "license_category": "taic-sovereign-only",
            "allow_public": False,
        },
    ]
    _write_json(bronze_dir / "datasets.json", bronze_datasets)
    _write_json(bronze_dir / "resources.json", bronze_resources)
    _write_json(bronze_dir / "superseded_history.json", {})
    _write_json(
        bronze_dir / "state.json",
        {
            "schema_version": 1,
            "last_sync_at": "2026-12-25T14:08:20Z",
            "last_successful_export_at": "2026-12-25T12:27:02Z",
            "export_sha256": "a" * 64,
            "export_record_count": len(bronze_datasets),
            "detail_fetched_count": 6,
            "detail_error_count": 1,
            "detail_pending_count": 0,
            "resource_count": len(bronze_resources),
            "local_lag": local_lag,
        },
    )

    result: dict[str, Path] = {
        "jul_census": jul_census,
        "jul_candidates": jul_candidates,
        "oct_catalog": oct_catalog,
        "bronze_dir": bronze_dir,
    }

    if include_prev_bronze:
        prev_dir = tmp_path / "prev_bronze"
        prev_datasets = [dict(d) for d in bronze_datasets if d["pid"] != PID_ADDED_DEC_TAIC]
        prev_resources = [
            dict(bronze_resources[0]),
            {
                **bronze_resources[1],
                "hash": HASH_MOD_OLD,
                "official_token_count": 350,
                "size": 380,
            },
            {
                **bronze_resources[2],
                "rid": RID_OLD_SUPERSEDED,
                "resource_key": RID_OLD_SUPERSEDED[6:],
                "name": "env-c-v1.json",
                "hash": HASH_SUPERSEDED,
            },
            {
                **bronze_resources[4],
                "rid": RID_REMOVED,
                "resource_key": RID_REMOVED[6:],
                "name": "old-removed.pdf",
                "hash": HASH_REMOVED,
            },
        ]
        _write_json(prev_dir / "datasets.json", prev_datasets)
        _write_json(prev_dir / "resources.json", prev_resources)
        _write_json(prev_dir / "superseded_history.json", {})
        _write_json(
            prev_dir / "state.json",
            {
                "schema_version": 1,
                "last_sync_at": "2026-12-20T03:00:00Z",
                "export_sha256": "b" * 64,
                "export_record_count": len(prev_datasets),
                "detail_fetched_count": 5,
                "detail_error_count": 1,
                "detail_pending_count": 0,
                "resource_count": len(prev_resources),
                "local_lag": None,
            },
        )
        result["prev_bronze_dir"] = prev_dir

    return result


def test_build_and_validate_historical_backfill_reconciles_tables(tmp_path: Path) -> None:
    inputs = _build_fixture_inputs(tmp_path, oct_pii_email="leak.test@example.gov.tw")
    out_dir = tmp_path / "gold"

    summary = telemetry.build_telemetry(
        bronze_dir=inputs["bronze_dir"],
        output_dir=out_dir,
        jul_census_path=inputs["jul_census"],
        jul_candidates_path=inputs["jul_candidates"],
        oct_catalog_path=inputs["oct_catalog"],
    )

    # Exactly 4 public artifacts; no sync_status.json or batches/.
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "changes.parquet",
        "datasets.parquet",
        "resources.parquet",
        "telemetry.json",
    ]

    tel_path = out_dir / "telemetry.json"
    tel_bytes = tel_path.read_bytes()
    assert len(tel_bytes) < telemetry.MAX_TELEMETRY_BYTES
    tel = json.loads(tel_bytes.decode("utf-8"))

    # No local paths or unredacted PII leaked anywhere.
    assert str(tmp_path) not in tel_bytes.decode("utf-8")
    scan_public_record_for_pii(tel)

    # Deterministic byte-for-byte output across rebuilds.
    out_dir_2 = tmp_path / "gold_2"
    telemetry.build_telemetry(
        bronze_dir=inputs["bronze_dir"],
        output_dir=out_dir_2,
        jul_census_path=inputs["jul_census"],
        jul_candidates_path=inputs["jul_candidates"],
        oct_catalog_path=inputs["oct_catalog"],
    )
    assert tel_bytes == (out_dir_2 / "telemetry.json").read_bytes()

    # Load all 3 Parquet tables and verify schema + PII + exact reconciliation.
    ds_tbl = pq.read_table(out_dir / "datasets.parquet")
    res_tbl = pq.read_table(out_dir / "resources.parquet")
    chg_tbl = pq.read_table(out_dir / "changes.parquet")

    assert ds_tbl.num_rows == 7
    assert res_tbl.num_rows == 6
    assert summary["artifacts"]["datasets.parquet"]["row_count"] == 7
    assert summary["artifacts"]["resources.parquet"]["row_count"] == 6

    ds_rows = ds_tbl.to_pylist()
    ds_by_pid = {row["pid"]: row for row in ds_rows}
    assert len(ds_by_pid) == 7

    # Single-element lists normalized cleanly to strings.
    assert ds_by_pid[PID_PERSIST_OGDL]["language_tag"] == "正體中文"
    assert ds_by_pid[PID_PERSIST_OGDL]["release_year_start"] == "2026"

    # Detail error row stays in denominator with NULL official_all_token_count.
    err_row = ds_by_pid[PID_ERROR_404]
    assert err_row["detail_fetch_status"] == "error"
    assert err_row["detail_fetch_error"] == "http_404"
    assert err_row["official_all_token_count"] is None
    assert err_row["data_completeness"] == "export_only_detail_error"

    # Check resource_key == rid[6:] and default lifecycle_status.
    res_rows = res_tbl.to_pylist()
    for row in res_rows:
        assert row["resource_key"] == row["rid"][6:]
        assert row["lifecycle_status"] == "active"
        assert row["superseded_by_rid"] is None

    # Check jul -> oct diff: NO fake added for uncovered TAIC license;
    # NO false metadata_updated from Asia/Taipei vs UTC timestamps.
    chg_rows = chg_tbl.to_pylist()
    assert all(len(r["change_id"]) == 64 for r in chg_rows)
    jul_oct = [r for r in chg_rows if r["snapshot_from"] == "2026-07-26"]
    assert {(r["event_type"], r["pid"]) for r in jul_oct} == {
        ("dataset_added", PID_ADDED_OCT_OGDL),
        ("dataset_added", PID_ADDED_OCT_PDDL),
        ("dataset_removed", PID_REMOVED_JUL),
    }
    for row in jul_oct:
        assert row["snapshot_from_completeness"] == "partial_candidate_subset"
        assert row["comparability"] == "partial_covered_licenses_only"

    # Check oct -> dec diff: ZERO fake resource_added; real dataset changes;
    # http_404 keeps NULL after_all_size and does NOT emit false license_changed.
    oct_dec = [r for r in chg_rows if r["snapshot_from"] == "2026-10-11"]
    assert all(r["entity_type"] == "dataset" for r in oct_dec)
    assert all(r["comparability"] == "full_dataset_catalog" for r in oct_dec)
    oct_dec_pairs = {(r["event_type"], r["pid"]) for r in oct_dec}
    assert oct_dec_pairs == {
        ("dataset_added", PID_ADDED_DEC_TAIC),
        ("dataset_removed", PID_REMOVED_OCT_OGDL),
        ("dataset_license_changed", PID_LIC_CHANGED),
        ("dataset_metadata_updated", PID_TAIC_OLD),
        ("dataset_metadata_updated", PID_LIC_CHANGED),
        ("dataset_metadata_updated", PID_ERROR_404),
    }
    # Ensure description text itself is NOT echoed into changes.parquet.
    for row in oct_dec:
        if row["event_type"] == "dataset_metadata_updated" and row["pid"] == PID_TAIC_OLD:
            assert "description" in (row["changed_fields"] or "")
    err_change = next(r for r in oct_dec if r["pid"] == PID_ERROR_404)
    assert err_change["before_all_size"] == 700
    assert err_change["after_all_size"] is None

    # Check denominators reconcile 100% with Parquet tables.
    den = tel["denominators"]
    assert den["datasets_total"] == 7
    assert den["datasets_detail_ok"] == 6
    assert den["datasets_detail_error"] == 1
    assert den["resources_active"] == 6
    assert den["resources_missing_json_path"] == 1
    assert den["official_all_token_count_sum"] == 2150
    assert den["official_resource_token_count_sum"] == 2150
    assert den["token_sum_reconciled"] is True
    assert tel["local_lag"] is None

    # Check time_series backwards reconstruction matches historical inputs exactly.
    ts_by_date = {p["snapshot_date"]: p for p in tel["time_series"]}
    assert ts_by_date["2026-07-26"]["datasets_total"] == 4
    assert ts_by_date["2026-07-26"]["datasets_candidate_subset"] == 3
    assert ts_by_date["2026-07-26"]["allow_public_datasets"] == 2
    assert ts_by_date["2026-07-26"]["candidate_subset_official_all_token_count"] == 350
    assert ts_by_date["2026-07-26"]["official_all_token_count"] is None
    assert ts_by_date["2026-07-26"]["license_counts"] == {
        "ogdl-1.0": 2,
        "odc-other": 1,
        "taic-sovereign-only": 1,
    }

    assert ts_by_date["2026-10-11"]["datasets_total"] == 7
    assert ts_by_date["2026-10-11"]["allow_public_datasets"] == 3
    assert ts_by_date["2026-10-11"]["official_all_token_count"] is None
    assert ts_by_date["2026-10-11"]["all_size_bytes"] == 10100
    assert ts_by_date["2026-10-11"]["resources_total"] is None
    assert ts_by_date["2026-10-11"]["license_counts"] == {
        "ogdl-1.0": 3,
        "taic-sovereign-only": 3,
        "odc-other": 1,
    }

    assert ts_by_date["2026-12-25"]["datasets_total"] == 7
    assert ts_by_date["2026-12-25"]["allow_public_datasets"] == 3
    assert ts_by_date["2026-12-25"]["official_all_token_count"] == 2150
    assert ts_by_date["2026-12-25"]["resources_total"] == 6

    # Check organizations concentration.
    orgs = tel["organizations"]
    assert orgs["top_organizations"][0]["org_name"] == "環境部"
    assert orgs["top_organizations"][0]["official_token_count"] == 1500
    assert orgs["top_organizations"][0]["ogdl_public_tokens"] == 1500

    # Validation passes cleanly.
    report = telemetry.validate_telemetry_bundle(
        out_dir,
        expected_telemetry_sha256=_sha256(tel_path),
    )
    assert report["valid"] is True
    assert report["pii_scan"] == "passed"


def test_resource_diff_detects_superseded_removed_added_and_content_changed(
    tmp_path: Path,
) -> None:
    lag = {
        "local_manifest_sha256": "c" * 64,
        "missing_files_count": 1,
        "missing_official_token_count": 150,
        "missing_official_token_ratio": 0.069767,
    }
    inputs = _build_fixture_inputs(tmp_path, local_lag=lag, include_prev_bronze=True)
    out_dir = tmp_path / "gold_res"

    telemetry.build_telemetry(
        bronze_dir=inputs["bronze_dir"],
        output_dir=out_dir,
        previous_bronze_dir=inputs["prev_bronze_dir"],
    )

    res_rows = {r["rid"]: r for r in pq.read_table(out_dir / "resources.parquet").to_pylist()}
    assert res_rows[RID_OLD_SUPERSEDED]["lifecycle_status"] == "superseded"
    assert res_rows[RID_OLD_SUPERSEDED]["superseded_by_rid"] == RID_NEW_SUPERSEDING
    assert res_rows[RID_REMOVED]["lifecycle_status"] == "removed"
    assert res_rows[RID_REMOVED]["superseded_by_rid"] is None
    assert res_rows[RID_NEW_SUPERSEDING]["lifecycle_status"] == "active"

    chg_rows = pq.read_table(out_dir / "changes.parquet").to_pylist()
    res_events = {(r["event_type"], r["rid"]) for r in chg_rows if r["entity_type"] == "resource"}
    assert ("resource_superseded", RID_OLD_SUPERSEDED) in res_events
    assert ("resource_removed", RID_REMOVED) in res_events
    assert ("resource_content_changed", RID_CONTENT_MOD) in res_events
    assert ("resource_added", RID_NEW_SUPERSEDING) in res_events
    assert ("resource_added", RID_ADDED) in res_events

    tel = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))
    assert tel["denominators"]["resources_total"] == 8
    assert tel["denominators"]["resources_active"] == 6
    assert tel["denominators"]["resources_superseded"] == 1
    assert tel["denominators"]["resources_removed"] == 1
    assert tel["denominators"]["official_resource_token_count_sum"] == 2150
    assert tel["local_lag"] == lag
    telemetry.validate_telemetry_bundle(out_dir)


@pytest.mark.parametrize(
    ("target_file", "column", "bad_value"),
    [
        ("datasets.parquet", "description", "聯絡信箱 evil@example.gov.tw"),
        ("resources.parquet", "name", "檔案聯絡人 bad.person@example.org"),
        ("changes.parquet", "org_name", "測試機關 test@example.tw"),
    ],
)
def test_validate_fails_closed_on_injected_pii_in_parquet_without_echoing(
    tmp_path: Path,
    target_file: str,
    column: str,
    bad_value: str,
) -> None:
    inputs = _build_fixture_inputs(tmp_path)
    out_dir = tmp_path / "gold"
    telemetry.build_telemetry(
        bronze_dir=inputs["bronze_dir"],
        output_dir=out_dir,
        jul_census_path=inputs["jul_census"],
        jul_candidates_path=inputs["jul_candidates"],
        oct_catalog_path=inputs["oct_catalog"],
    )

    # Inject fake email directly into Parquet and refresh its recorded hash/size
    # so the test proves the PII scanner itself blocks it (not only sha256).
    path = out_dir / target_file
    tbl = pq.read_table(path)
    col_idx = tbl.schema.get_field_index(column)
    values = tbl.column(col_idx).to_pylist()
    values[0] = bad_value
    tbl = tbl.set_column(col_idx, tbl.schema.field(col_idx), pa.array(values, type=pa.string()))
    pq.write_table(tbl, path, compression="zstd")

    tel_path = out_dir / "telemetry.json"
    tel = json.loads(tel_path.read_text(encoding="utf-8"))
    tel["artifacts"][target_file]["sha256"] = _sha256(path)
    tel["artifacts"][target_file]["size_bytes"] = path.stat().st_size
    tel_path.write_text(json.dumps(tel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    secret_email = bad_value.split()[-1]
    with pytest.raises(PiiLeakError) as exc_info:
        telemetry.validate_telemetry_bundle(out_dir)
    assert secret_email not in str(exc_info.value)


def test_validate_fails_on_tampered_telemetry_metric_and_parquet_hash(tmp_path: Path) -> None:
    inputs = _build_fixture_inputs(tmp_path)
    out_dir = tmp_path / "gold"
    telemetry.build_telemetry(
        bronze_dir=inputs["bronze_dir"],
        output_dir=out_dir,
        jul_census_path=inputs["jul_census"],
        jul_candidates_path=inputs["jul_candidates"],
        oct_catalog_path=inputs["oct_catalog"],
    )

    tel_path = out_dir / "telemetry.json"
    original_tel = tel_path.read_text(encoding="utf-8")
    tampered = json.loads(original_tel)
    tampered["denominators"]["datasets_total"] += 1
    tel_path.write_text(json.dumps(tampered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(telemetry.TelemetryValidationError):
        telemetry.validate_telemetry_bundle(out_dir)

    # Restore telemetry.json, tamper with a Parquet file, confirm sha256 mismatch.
    tel_path.write_text(original_tel, encoding="utf-8")
    ds_path = out_dir / "datasets.parquet"
    tbl = pq.read_table(ds_path)
    idx = tbl.schema.get_field_index("official_all_token_count")
    vals = tbl.column(idx).to_pylist()
    vals[0] = (vals[0] or 0) + 999
    tbl = tbl.set_column(idx, tbl.schema.field(idx), pa.array(vals, type=pa.int64()))
    pq.write_table(tbl, ds_path, compression="zstd")
    with pytest.raises(telemetry.TelemetryValidationError):
        telemetry.validate_telemetry_bundle(out_dir)


def test_validate_rejects_forbidden_extra_files_and_oversized_telemetry(tmp_path: Path) -> None:
    inputs = _build_fixture_inputs(tmp_path)
    out_dir = tmp_path / "gold"
    telemetry.build_telemetry(
        bronze_dir=inputs["bronze_dir"],
        output_dir=out_dir,
        jul_census_path=inputs["jul_census"],
        jul_candidates_path=inputs["jul_candidates"],
        oct_catalog_path=inputs["oct_catalog"],
    )

    sync_path = out_dir / "sync_status.json"
    sync_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(telemetry.TelemetryValidationError):
        telemetry.validate_telemetry_bundle(out_dir)
    sync_path.unlink()

    tel_path = out_dir / "telemetry.json"
    tel = json.loads(tel_path.read_text(encoding="utf-8"))
    tel["limitations"].append("x" * telemetry.MAX_TELEMETRY_BYTES)
    tel_path.write_text(json.dumps(tel), encoding="utf-8")
    with pytest.raises(telemetry.TelemetryValidationError):
        telemetry.validate_telemetry_bundle(out_dir)


def test_validate_rejects_forbidden_column_in_parquet(tmp_path: Path) -> None:
    inputs = _build_fixture_inputs(tmp_path)
    out_dir = tmp_path / "gold"
    telemetry.build_telemetry(
        bronze_dir=inputs["bronze_dir"],
        output_dir=out_dir,
        jul_census_path=inputs["jul_census"],
        jul_candidates_path=inputs["jul_candidates"],
        oct_catalog_path=inputs["oct_catalog"],
    )

    ds_path = out_dir / "datasets.parquet"
    tbl = pq.read_table(ds_path).append_column("notes", pa.array(["x"] * 7, type=pa.string()))
    pq.write_table(tbl, ds_path, compression="zstd")
    with pytest.raises((PiiLeakError, telemetry.TelemetryValidationError)):
        telemetry.validate_telemetry_bundle(out_dir)


def test_failed_rebuild_never_overwrites_previous_good_output(tmp_path: Path) -> None:
    inputs = _build_fixture_inputs(tmp_path)
    out_dir = tmp_path / "gold"
    telemetry.build_telemetry(
        bronze_dir=inputs["bronze_dir"],
        output_dir=out_dir,
        jul_census_path=inputs["jul_census"],
        jul_candidates_path=inputs["jul_candidates"],
        oct_catalog_path=inputs["oct_catalog"],
    )
    before_hashes = {p.name: _sha256(p) for p in out_dir.iterdir()}

    # Poison bronze url (unredacted allowed field) so fail-closed PII scan aborts rebuild.
    ds_json = inputs["bronze_dir"] / "datasets.json"
    ds_data = json.loads(ds_json.read_text(encoding="utf-8"))
    ds_data[0]["url"] = "https://example.gov.tw/dataset?email=poison@example.gov.tw"
    ds_json.write_text(json.dumps(ds_data, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(PiiLeakError) as exc_info:
        telemetry.build_telemetry(
            bronze_dir=inputs["bronze_dir"],
            output_dir=out_dir,
            jul_census_path=inputs["jul_census"],
            jul_candidates_path=inputs["jul_candidates"],
            oct_catalog_path=inputs["oct_catalog"],
        )
    assert "poison@example.gov.tw" not in str(exc_info.value)

    after_hashes = {p.name: _sha256(p) for p in out_dir.iterdir()}
    assert after_hashes == before_hashes


def test_cli_gold_build_and_validate_commands(tmp_path: Path) -> None:
    inputs = _build_fixture_inputs(tmp_path)
    out_dir = tmp_path / "gold_cli"

    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    assert "gold" in help_res.output

    build_res = runner.invoke(
        app,
        [
            "gold",
            "build-telemetry",
            "--bronze-dir",
            str(inputs["bronze_dir"]),
            "--output-dir",
            str(out_dir),
            "--jul-census",
            str(inputs["jul_census"]),
            "--jul-candidates",
            str(inputs["jul_candidates"]),
            "--oct-catalog",
            str(inputs["oct_catalog"]),
            "--json-summary",
        ],
    )
    assert build_res.exit_code == 0, build_res.output
    summary = json.loads(build_res.output)
    assert summary["artifacts"]["datasets.parquet"]["row_count"] == 7

    val_res = runner.invoke(
        app,
        ["gold", "validate-telemetry", "--telemetry-dir", str(out_dir), "--json-summary"],
    )
    assert val_res.exit_code == 0, val_res.output
    assert json.loads(val_res.output)["valid"] is True

    # Tamper telemetry.json -> CLI exits non-zero.
    tel_path = out_dir / "telemetry.json"
    tampered = json.loads(tel_path.read_text(encoding="utf-8"))
    tampered["denominators"]["datasets_total"] = 999
    tel_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    bad_val_res = runner.invoke(
        app, ["gold", "validate-telemetry", "--telemetry-dir", str(out_dir)]
    )
    assert bad_val_res.exit_code != 0


def test_build_telemetry_computes_local_lag_from_manifest_without_modifying_bronze(
    tmp_path: Path,
) -> None:
    inputs = _build_fixture_inputs(tmp_path)
    state_path = inputs["bronze_dir"] / "state.json"
    before_state = state_path.read_text(encoding="utf-8")

    manifest_path = _write_json(
        tmp_path / "local_snapshot_manifest.json",
        {
            "entries": [
                {"resource_key": RID_KEEP[6:]},
                {"resource_key": RID_CONTENT_MOD[6:]},
            ]
        },
    )
    out_dir = tmp_path / "gold_lag"
    telemetry.build_telemetry(
        bronze_dir=inputs["bronze_dir"],
        output_dir=out_dir,
        local_manifest_path=manifest_path,
    )

    assert state_path.read_text(encoding="utf-8") == before_state
    tel = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))
    lag = tel["local_lag"]
    assert lag is not None
    assert lag["local_files_total"] == 2
    assert lag["matched_files_count"] == 2
    assert lag["missing_files_count"] == 4
    assert lag["missing_official_token_count"] == 1150
    assert lag["hash_mismatches_count"] == 0
    telemetry.validate_telemetry_bundle(out_dir)
