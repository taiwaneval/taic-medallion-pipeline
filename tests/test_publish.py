"""Offline tests for TAI-693 publishing, removals_log, manifest compression, and alerting."""

from __future__ import annotations

import gzip
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from typer.testing import CliRunner

from taic_pipe.cli import app
from taic_pipe.gold import telemetry
from taic_pipe.pii import PiiLeakError
from taic_pipe.publish import (
    FAILURE_ISSUE_MARKER,
    HASH_ALIGNMENT_NOTE,
    LAG_ISSUE_MARKER,
    REMOVAL_ANOMALY_ISSUE_MARKER,
    REMOVALS_LOG_FILE,
    GitHubIssueClient,
    PublishValidationError,
    build_daily_gold,
    build_removals_log,
    compress_local_manifest,
    evaluate_alerts,
    hydrate_bronze_from_gold,
    notify_github_issues,
    publish_to_git_branch,
    publish_to_hf,
    validate_local_manifest_gz,
    validate_removals_log,
)
from taic_pipe.publish.removals import RemovalsValidationError

runner = CliRunner()


def _pid(idx: int) -> str:
    return f"11111111-1111-4111-8111-{idx:012d}"


def _rid(idx: int) -> str:
    return f"aaaa00{idx:02x}-0001-4001-8001-{idx:012d}"


def _hash(ch: str) -> str:
    return ch * 40


def _dataset_row(
    idx: int,
    *,
    org_name: str = "環境部",
    license_category: str = "ogdl-1.0",
    allow_public: bool = True,
    od_type: str = "Y",
    tokens: int | None = 1000,
    size: int = 500,
    detail_status: str = "ok",
    detail_error: str | None = None,
    modified: str = "2026-12-20T00:00:00Z",
) -> dict[str, Any]:
    pid = _pid(idx)
    return {
        "pid": pid,
        "title": f"Dataset {idx}",
        "description": f"Safe synthetic description {idx}",
        "keywords": "test",
        "org_name": org_name,
        "gov_type": "central",
        "license_id": (
            "84e91e83-6ac4-4d45-bf11-ad95bc1e0815"
            if license_category == "ogdl-1.0"
            else "151885af-9431-477d-8d0f-e4391c31606c"
        ),
        "license_name": (
            "政府資料開放授權條款-第1版"
            if license_category == "ogdl-1.0"
            else "臺灣主權AI訓練語料授權條款-第1版"
        ),
        "license_effective_date": "2026-01-01",
        "od_type": od_type,
        "export_license_name": (
            "政府資料開放授權條款-第1版"
            if license_category == "ogdl-1.0"
            else "臺灣主權AI訓練語料授權條款-第1版"
        ),
        "export_od_type": od_type,
        "license_category": license_category,
        "allow_public": allow_public,
        "application_tag": "qa",
        "language_tag": "zh-TW",
        "textual_tag": "news",
        "release_year_start": "2025",
        "release_year_end": "2026",
        "coverage_temporal_start": None,
        "coverage_temporal_end": None,
        "coverage_spatial": "TW",
        "export_size_bytes": size,
        "all_size": size if detail_status == "ok" else None,
        "official_all_token_count": tokens if detail_status == "ok" else None,
        "resource_count": 1 if detail_status == "ok" else 0,
        "created": "2026-01-01T00:00:00Z",
        "changed": modified,
        "metadata_changed": modified,
        "export_created_at": "2026-01-01T00:00:00Z",
        "export_modified_at": modified,
        "detail_fetch_status": detail_status,
        "detail_fetch_error": detail_error,
        "detail_fetched_at": "2026-12-25T00:00:00Z",
        "url": f"https://taic.moda.gov.tw/dataset/{pid}",
    }


def _resource_row(
    idx: int,
    *,
    dataset_idx: int | None = None,
    digest: str | None = None,
    tokens: int | None = 1000,
    size: int = 500,
    license_category: str = "ogdl-1.0",
    allow_public: bool = True,
) -> dict[str, Any]:
    ds_idx = idx if dataset_idx is None else dataset_idx
    rid = _rid(idx)
    return {
        "rid": rid,
        "resource_key": rid[6:],
        "pid": _pid(ds_idx),
        "name": f"res-{idx}",
        "description": f"Synthetic resource {idx}",
        "file_format": "JSON",
        "size": size,
        "hash": digest or _hash(f"{idx % 10}"),
        "json_path": f"data/{rid[6:]}.json",
        "json_size": size,
        "official_token_count": tokens,
        "queue_status": "done",
        "queue_retry_count": 0,
        "created": "2026-01-01T00:00:00Z",
        "changed": "2026-12-20T00:00:00Z",
        "metadata_changed": "2026-12-20T00:00:00Z",
        "last_modified": "2026-12-20T00:00:00Z",
        "url": f"https://taic.moda.gov.tw/resource/{rid}",
        "license_category": license_category,
        "allow_public": allow_public,
    }


def _write_bronze(
    bronze_dir: Path,
    *,
    datasets: list[dict[str, Any]],
    resources: list[dict[str, Any]],
    last_sync_at: str,
    export_sha256: str = "a" * 64,
    local_lag: dict[str, Any] | None = None,
) -> Path:
    bronze_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "schema_version": 1,
        "last_sync_at": last_sync_at,
        "last_successful_export_at": last_sync_at,
        "export_sha256": export_sha256,
        "export_record_count": len(datasets),
        "detail_fetched_count": sum(1 for d in datasets if d["detail_fetch_status"] == "ok"),
        "detail_error_count": sum(1 for d in datasets if d["detail_fetch_status"] == "error"),
        "detail_pending_count": sum(1 for d in datasets if d["detail_fetch_status"] == "pending"),
        "resource_count": len(resources),
        "info_requests_made": 0,
        "info_succeeded_this_run": 0,
        "info_failed_this_run": 0,
        "is_initial_snapshot": False,
        "diff_counts": {},
        "local_lag": local_lag,
    }
    (bronze_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    (bronze_dir / "datasets.json").write_text(json.dumps(datasets, indent=2), encoding="utf-8")
    (bronze_dir / "resources.json").write_text(json.dumps(resources, indent=2), encoding="utf-8")
    (bronze_dir / "superseded_history.json").write_text("{}", encoding="utf-8")
    (bronze_dir / "diff.json").write_text('{"counts":{}}', encoding="utf-8")
    return bronze_dir


def _build_fixture_gold(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create prev_bronze -> curr_bronze -> gold bundle with removal, supersede, tightening, 404."""
    prev_ds = [
        _dataset_row(1, org_name="環境部", tokens=2000),  # stays, resource superseded
        _dataset_row(2, org_name="文化部", tokens=3000),  # removed from export list
        _dataset_row(
            3, org_name="教育部", tokens=1000, license_category="ogdl-1.0", allow_public=True
        ),
        _dataset_row(4, org_name="交通部", tokens=1500),  # stays, resource removed
        _dataset_row(
            5, org_name="消防局", tokens=None, detail_status="error", detail_error="http_404"
        ),
    ]
    prev_res = [
        _resource_row(1, dataset_idx=1, digest=_hash("1"), tokens=2000),
        _resource_row(2, dataset_idx=2, digest=_hash("2"), tokens=3000),
        _resource_row(3, dataset_idx=3, digest=_hash("3"), tokens=1000),
        _resource_row(4, dataset_idx=4, digest=_hash("4"), tokens=1500),
    ]

    curr_ds = [
        _dataset_row(1, org_name="環境部", tokens=2000),
        # dataset 2 removed from export list
        _dataset_row(
            3,
            org_name="教育部",
            tokens=1000,
            license_category="taic-sovereign-only",
            allow_public=False,
            od_type="N",
        ),
        _dataset_row(4, org_name="交通部", tokens=0, size=0),
        _dataset_row(
            5, org_name="消防局", tokens=None, detail_status="error", detail_error="http_404"
        ),
        _dataset_row(
            6, org_name="衛福部", tokens=None, detail_status="error", detail_error="http_500"
        ),
    ]
    curr_res = [
        # rid(10) replaces rid(1) with identical hash -> resource_superseded
        _resource_row(10, dataset_idx=1, digest=_hash("1"), tokens=2000),
        _resource_row(
            3,
            dataset_idx=3,
            digest=_hash("3"),
            tokens=1000,
            license_category="taic-sovereign-only",
            allow_public=False,
        ),
    ]
    # Note: resource_row(4) removed without replacement -> resource_removed

    prev_bronze = _write_bronze(
        tmp_path / "prev_bronze",
        datasets=prev_ds,
        resources=prev_res,
        last_sync_at="2026-12-24T12:00:00Z",
    )
    curr_bronze = _write_bronze(
        tmp_path / "curr_bronze",
        datasets=curr_ds,
        resources=curr_res,
        last_sync_at="2026-12-25T12:00:00Z",
        export_sha256="b" * 64,
        local_lag={
            "local_manifest_sha256": "c" * 64,
            "catalog_resources_total": 2,
            "catalog_official_tokens_total": 3000,
            "catalog_resources_missing_token_count": 0,
            "local_files_total": 2,
            "matched_files_count": 1,
            "hash_mismatches_count": 0,
            "missing_files_count": 1,
            "missing_files_ratio": 0.5,
            "missing_official_token_count": 1000,
            "missing_resources_without_token_count": 0,
            "missing_official_token_ratio": 0.333333,
            "local_only_files_count": 2,
            "local_superseded_count": 1,
            "local_removed_count": 1,
            "detail_fetch_pending_datasets": 0,
        },
    )
    gold_dir = tmp_path / "gold"
    telemetry.build_telemetry(
        bronze_dir=curr_bronze,
        previous_bronze_dir=prev_bronze,
        output_dir=gold_dir,
    )
    return gold_dir, prev_bronze, curr_bronze


def test_build_removals_log_projects_events_and_separates_http_errors(tmp_path: Path) -> None:
    gold_dir, _, _ = _build_fixture_gold(tmp_path)
    out_path = tmp_path / "publish" / REMOVALS_LOG_FILE

    result = build_removals_log(gold_dir, output_path=out_path)
    payload = result["payload"]
    val = result["validation"]

    assert val["valid"] is True
    assert val["pii_scan"] == "passed"
    assert out_path.exists()
    # gold_dir stays strictly at the 4 TAI-690 files
    assert {p.name for p in gold_dir.iterdir()} == set(telemetry.EXPECTED_BUNDLE_FILES)

    summary = payload["summary"]
    assert summary["counts"] == {
        "dataset_removed": 1,
        "resource_removed": 2,  # rid(2) from removed dataset + rid(4)
        "resource_superseded": 1,  # rid(1) -> rid(10)
        "dataset_license_changed": 1,  # dataset 3 tightened
        "license_tightening": 1,
    }
    # http_404 and http_500 are kept strictly separate from dataset_removed!
    assert summary["detail_fetch_errors_count"] == 2
    assert summary["detail_fetch_errors_by_code"] == {"http_404": 1, "http_500": 1}
    assert {e["pid"] for e in payload["detail_fetch_errors"]} == {_pid(5), _pid(6)}
    assert all(
        e["observation_type"] == "dataset_info_fetch_error" for e in payload["detail_fetch_errors"]
    )

    iv = payload["intervals"][0]
    assert iv["snapshot_from"] == "2026-12-24"
    assert iv["snapshot_to"] == "2026-12-25"
    assert iv["removed_token_summary"]["dataset_removed_official_token_count"] == 3000
    assert iv["removed_token_summary"]["catalog_official_tokens_denominator"] == 3000
    assert iv["removed_token_summary"]["dataset_removed_official_token_share"] == pytest.approx(1.0)
    assert iv["anomaly_flags"]["removed_token_share_gt_threshold"] is True
    assert iv["anomaly_flags"]["license_tightening_detected"] is True
    assert iv["anomaly_flags"]["any_triggered"] is True

    sup_ev = iv["events"]["resource_superseded"][0]
    assert sup_ev["observation_type"] == "resource_id_replaced"
    assert sup_ev["rid"] == _rid(1)
    assert sup_ev["superseded_by_rid"] == _rid(10)

    lic_ev = iv["events"]["dataset_license_changed"][0]
    assert lic_ev["is_tightening"] is True
    assert lic_ev["before_allow_public"] is True
    assert lic_ev["after_allow_public"] is False

    # Zero description / title / raw text anywhere
    raw_text = out_path.read_text(encoding="utf-8")
    assert "Synthetic" not in raw_text
    assert '"description"' not in raw_text


def test_build_removals_log_reports_null_tokens_when_prior_snapshot_lacked_counts(
    tmp_path: Path,
) -> None:
    oct_path = tmp_path / "oct.json"
    oct_path.write_text(
        json.dumps(
            {
                "payload": {
                    "total": 2,
                    "records": [
                        {
                            "pid": _pid(1),
                            "title": "Keep",
                            "description": "Desc",
                            "org_name": "環境部",
                            "gov_type": "central",
                            "license_id": "84e91e83-6ac4-4d45-bf11-ad95bc1e0815",
                            "license_name": "政府資料開放授權條款-第1版",
                            "od_type": "Y",
                            "all_size": 100,
                        },
                        {
                            "pid": _pid(2),
                            "title": "Absent Later",
                            "description": "Should never leak into removals_log",
                            "org_name": "文化部",
                            "gov_type": "central",
                            "license_id": "84e91e83-6ac4-4d45-bf11-ad95bc1e0815",
                            "license_name": "政府資料開放授權條款-第1版",
                            "od_type": "Y",
                            "all_size": 250,
                        },
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    curr_bronze = _write_bronze(
        tmp_path / "curr",
        datasets=[_dataset_row(1, tokens=500)],
        resources=[_resource_row(1, dataset_idx=1, tokens=500)],
        last_sync_at="2026-12-25T10:00:00Z",
    )
    gold_dir = tmp_path / "gold"
    telemetry.build_telemetry(
        bronze_dir=curr_bronze,
        oct_catalog_path=oct_path,
        output_dir=gold_dir,
    )
    payload = build_removals_log(gold_dir)["payload"]
    tok_summary = payload["intervals"][0]["removed_token_summary"]
    assert tok_summary["dataset_removed_official_token_count"] is None
    assert tok_summary["dataset_removed_records_with_tokens"] == 0
    assert tok_summary["dataset_removed_records_missing_tokens"] == 1
    assert tok_summary["dataset_removed_official_token_share"] is None
    assert tok_summary["dataset_removed_all_size_bytes_sum"] == 250


def test_validate_removals_log_blocks_description_and_pii(tmp_path: Path) -> None:
    gold_dir, _, _ = _build_fixture_gold(tmp_path)
    payload = build_removals_log(gold_dir)["payload"]

    with_desc = json.loads(json.dumps(payload))
    with_desc["intervals"][0]["events"]["dataset_removed"][0]["description"] = "forbidden"
    with pytest.raises(RemovalsValidationError, match="Forbidden keys"):
        validate_removals_log(with_desc)

    with_pii = json.loads(json.dumps(payload))
    with_pii["intervals"][0]["events"]["dataset_removed"][0]["org_name"] = "contact@example.gov.tw"
    with pytest.raises(PiiLeakError):
        validate_removals_log(with_pii)

    with_bad_tight = json.loads(json.dumps(payload))
    with_bad_tight["intervals"][0]["events"]["dataset_license_changed"][0]["is_tightening"] = False
    with pytest.raises(RemovalsValidationError, match="is_tightening"):
        validate_removals_log(with_bad_tight)


def test_compress_and_validate_manifest_gz(tmp_path: Path) -> None:
    file_entry: dict[str, Any] = {
        "snapshot_id": "20261224",
        "snapshot_zip_sha256": "1" * 64,
        "resource_key": _rid(1)[6:],
        "file_sha256": "2" * 64,
        "content_sha256": "3" * 64,
        "file_size_bytes": 100,
        "parse_status": "ok",
    }
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": "2026-12-25T14:51:06Z",
        "latest_snapshot_id": "20261224",
        "hash_algorithm": "sha256",
        "snapshots": [
            {
                "snapshot_id": "20261224",
                "archive_filename": "taic-20261224.zip",
                "snapshot_zip_sha256": "1" * 64,
                "file_count": 1,
                "uncompressed_bytes": 100,
            }
        ],
        "files": [file_entry],
    }
    raw_path = tmp_path / "manifest.json"
    gz_path = tmp_path / "manifest.json.gz"
    raw_path.write_text(json.dumps(manifest), encoding="utf-8")

    rep1 = compress_local_manifest(raw_path, gz_path)
    bytes1 = gz_path.read_bytes()
    rep2 = compress_local_manifest(raw_path, gz_path)
    assert rep1["gz_sha256"] == rep2["gz_sha256"]
    assert gz_path.read_bytes() == bytes1  # deterministic mtime=0 gzip
    assert validate_local_manifest_gz(gz_path)["file_count"] == 1

    # Rejects unexpected raw text key
    bad_manifest: dict[str, Any] = {
        **manifest,
        "files": [{**file_entry, "content": "restricted body text"}],
    }
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(PublishValidationError, match="Non-allow-listed"):
        compress_local_manifest(bad_path, tmp_path / "bad.json.gz")

    # Rejects PII embedded in manifest values
    pii_manifest: dict[str, Any] = {
        **manifest,
        "files": [{**file_entry, "parse_status": "leak@example.gov.tw"}],
    }
    pii_path = tmp_path / "pii.json"
    pii_path.write_text(json.dumps(pii_manifest), encoding="utf-8")
    with pytest.raises(PiiLeakError):
        compress_local_manifest(pii_path, tmp_path / "pii.json.gz")

    corrupt = tmp_path / "corrupt.json.gz"
    corrupt.write_bytes(gzip.compress(b"{not json"))
    with pytest.raises(PublishValidationError, match="UTF-8 JSON"):
        validate_local_manifest_gz(corrupt)


class _FakeHfApi:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create_commit(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return type(
            "CommitInfo", (), {"commit_url": "https://huggingface.co/datasets/x/commit/1"}
        )()


def test_publish_to_hf_fail_closed_and_atomic_commit(tmp_path: Path) -> None:
    gold_dir, _, _ = _build_fixture_gold(tmp_path)
    rem_path = tmp_path / "publish" / REMOVALS_LOG_FILE
    build_removals_log(gold_dir, output_path=rem_path)

    manifest_raw = tmp_path / "manifest.json"
    manifest_raw.write_text(
        json.dumps({"files": [{"resource_key": _rid(1)[6:], "file_sha256": "a" * 64}]}),
        encoding="utf-8",
    )
    manifest_gz = tmp_path / "manifest.json.gz"
    compress_local_manifest(manifest_raw, manifest_gz)

    fake_api = _FakeHfApi()

    # Dry-run never calls HF API
    dry = publish_to_hf(
        gold_dir=gold_dir,
        removals_path=rem_path,
        manifest_gz_path=manifest_gz,
        hf_api=fake_api,  # type: ignore[arg-type]
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert fake_api.calls == []

    # Valid publish commits atomically with all 7 files
    res = publish_to_hf(
        gold_dir=gold_dir,
        removals_path=rem_path,
        manifest_gz_path=manifest_gz,
        hf_api=fake_api,  # type: ignore[arg-type]
        token="dummy-not-real",
    )
    assert res["dry_run"] is False
    assert len(fake_api.calls) == 1
    call = fake_api.calls[0]
    paths = [op.path_in_repo for op in call["operations"]]
    assert set(paths) == {
        "datasets.parquet",
        "resources.parquet",
        "changes.parquet",
        "telemetry.json",
        "removals_log.json",
        "README.md",
        "local_snapshot_manifest.json.gz",
    }
    readme_op = next(op for op in call["operations"] if op.path_in_repo == "README.md")
    assert "local_snapshot_manifest.json.gz" in readme_op.path_or_fileobj.decode("utf-8")
    assert "removals_log.json" in readme_op.path_or_fileobj.decode("utf-8")

    # upload_manifest_gz=False keeps README ref without re-uploading .gz
    fake_api.calls.clear()
    publish_to_hf(
        gold_dir=gold_dir,
        removals_path=rem_path,
        manifest_gz_path=manifest_gz,
        upload_manifest_gz=False,
        hf_api=fake_api,  # type: ignore[arg-type]
        token="dummy-not-real",
    )
    paths_no_gz = [op.path_in_repo for op in fake_api.calls[0]["operations"]]
    assert "local_snapshot_manifest.json.gz" not in paths_no_gz

    # Validation failure MUST NOT invoke HF upload
    fake_api.calls.clear()
    bad_rem = json.loads(rem_path.read_text(encoding="utf-8"))
    bad_rem["sources"]["changes.parquet"]["sha256"] = "0" * 64
    bad_rem_path = tmp_path / "stale_removals.json"
    bad_rem_path.write_text(json.dumps(bad_rem), encoding="utf-8")
    with pytest.raises(PublishValidationError, match="SHA-256"):
        publish_to_hf(
            gold_dir=gold_dir,
            removals_path=bad_rem_path,
            hf_api=fake_api,  # type: ignore[arg-type]
        )
    assert fake_api.calls == []

    # Tampered telemetry.json MUST NOT invoke HF upload
    tel_path = gold_dir / "telemetry.json"
    orig_tel = tel_path.read_bytes()
    tampered = json.loads(orig_tel.decode("utf-8"))
    tampered["denominators"]["datasets_total"] = 99999
    tel_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(telemetry.TelemetryValidationError):
        publish_to_hf(
            gold_dir=gold_dir,
            removals_path=rem_path,
            hf_api=fake_api,  # type: ignore[arg-type]
        )
    assert fake_api.calls == []
    tel_path.write_bytes(orig_tel)


def test_publish_to_git_branch_guards_main_and_skips_noop(tmp_path: Path) -> None:
    gold_dir, _, _ = _build_fixture_gold(tmp_path)
    rem_path = tmp_path / "publish" / REMOVALS_LOG_FILE
    build_removals_log(gold_dir, output_path=rem_path)

    commands: list[list[str]] = []

    def fake_git(cmd: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        commands.append(cmd_list)
        if cmd_list[:3] == ["git", "diff", "--cached"]:
            return subprocess.CompletedProcess(cmd_list, 1, "", "")
        if cmd_list[:3] == ["git", "worktree", "add"]:
            Path(cmd_list[4]).mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    # Protected branch refused before running git
    with pytest.raises(PublishValidationError, match="protected branch"):
        publish_to_git_branch(
            gold_dir=gold_dir,
            removals_path=rem_path,
            branch="main",
            git_runner=fake_git,
        )
    assert commands == []

    # Invalid telemetry refuses before running git
    with pytest.raises(telemetry.TelemetryValidationError):
        publish_to_git_branch(
            gold_dir=gold_dir,
            removals_path=rem_path,
            branch="telemetry",
            expected_telemetry_sha256="0" * 64,
            git_runner=fake_git,
        )
    assert commands == []

    # Valid run commits and pushes only telemetry.json & removals_log.json
    res = publish_to_git_branch(
        gold_dir=gold_dir,
        removals_path=rem_path,
        repo_dir=tmp_path,
        branch="telemetry",
        git_runner=fake_git,
    )
    assert res["changed"] is True
    assert res["pushed"] is True
    add_cmd = next(c for c in commands if c[:2] == ["git", "add"])
    assert add_cmd == ["git", "add", "telemetry.json", "removals_log.json"]
    push_cmd = next(c for c in commands if c[:2] == ["git", "push"])
    assert push_cmd == ["git", "push", "origin", "HEAD:refs/heads/telemetry"]
    assert "--force" not in push_cmd

    # No-op run does not commit or push
    commands.clear()

    def noop_git(cmd: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        commands.append(cmd_list)
        if cmd_list[:3] == ["git", "diff", "--cached"]:
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        if cmd_list[:3] == ["git", "worktree", "add"]:
            Path(cmd_list[4]).mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    res_noop = publish_to_git_branch(
        gold_dir=gold_dir,
        removals_path=rem_path,
        repo_dir=tmp_path,
        branch="telemetry",
        git_runner=noop_git,
    )
    assert res_noop["changed"] is False
    assert res_noop["pushed"] is False
    assert not any(c[:2] == ["git", "commit"] for c in commands)
    assert not any(c[:2] == ["git", "push"] for c in commands)


def test_github_alerts_dedup_lag_removal_notes_and_anomalies(tmp_path: Path) -> None:
    gold_dir, _, _ = _build_fixture_gold(tmp_path)
    tel_payload = json.loads((gold_dir / "telemetry.json").read_text(encoding="utf-8"))
    rem_payload = build_removals_log(gold_dir)["payload"]

    # Case 1: lag > 5% AND removal anomaly on as_of -> single combined lag issue
    ev = evaluate_alerts(tel_payload, rem_payload, lag_threshold=0.05)
    assert ev["lag_triggered"] is True
    assert ev["removal_anomaly_triggered"] is True
    assert ev["local_superseded_count"] == 1
    assert ev["local_removed_count"] == 1
    assert len(ev["issues_to_notify"]) == 1
    issue_body = ev["issues_to_notify"][0]["body"]
    assert LAG_ISSUE_MARKER in issue_body
    assert "local_superseded_count" in issue_body
    assert "local_removed_count" in issue_body
    assert HASH_ALIGNMENT_NOTE in issue_body
    assert "異常下架警示" in issue_body
    assert "http_404" in issue_body
    assert "http_500" in issue_body

    # Mock GitHub Issues API
    stored_issues: list[dict[str, Any]] = [
        {"number": 1, "title": "PR unrelated", "body": LAG_ISSUE_MARKER, "pull_request": {}}
    ]
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(200, json=stored_issues)
        if request.method == "POST":
            data = json.loads(request.content.decode("utf-8"))
            created = {"number": len(stored_issues) + 10, **data}
            stored_issues.append(created)
            return httpx.Response(201, json=created)
        if request.method == "PATCH":
            num = int(request.url.path.rsplit("/", 1)[-1])
            data = json.loads(request.content.decode("utf-8"))
            for item in stored_issues:
                if item["number"] == num:
                    item.update(data)
                    return httpx.Response(200, json=item)
            return httpx.Response(404, json={})
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        gh = GitHubIssueClient(token="dummy", client=http_client)
        # First run creates issue (ignoring the PR containing the marker)
        d1 = notify_github_issues(ev, github_client=gh)
        assert d1["actions"][0]["action"] == "created"
        # Second identical run skips (no spam)
        d2 = notify_github_issues(ev, github_client=gh)
        assert d2["actions"][0]["action"] == "skipped_existing"
        assert sum(1 for m, _ in calls if m == "POST") == 1
        # Updated ratio updates existing open issue via PATCH instead of creating a new one
        tel_updated = json.loads(json.dumps(tel_payload))
        tel_updated["local_lag"]["missing_official_token_ratio"] = 0.45
        ev2 = evaluate_alerts(tel_updated, rem_payload, lag_threshold=0.05)
        d3 = notify_github_issues(ev2, github_client=gh)
        assert d3["actions"][0]["action"] == "updated"
        assert sum(1 for m, _ in calls if m == "POST") == 1
        assert sum(1 for m, _ in calls if m == "PATCH") == 1

    # Case 2: lag <= 5% does NOT trigger lag even with high superseded/removed counts
    tel_low_lag = json.loads(json.dumps(tel_payload))
    tel_low_lag["local_lag"]["missing_official_token_ratio"] = 0.01
    tel_low_lag["local_lag"]["local_superseded_count"] = 500
    tel_low_lag["local_lag"]["local_removed_count"] = 500
    ev_low = evaluate_alerts(tel_low_lag, rem_payload, lag_threshold=0.05)
    assert ev_low["lag_triggered"] is False
    # Still raises standalone removal anomaly because as_of matches anomaly interval
    assert ev_low["removal_anomaly_triggered"] is True
    assert ev_low["issues_to_notify"][0]["marker"] == REMOVAL_ANOMALY_ISSUE_MARKER

    # Case 3: next day (as_of=2026-12-26) does NOT re-trigger 2026-12-25 historical anomaly
    tel_next_day = json.loads(json.dumps(tel_low_lag))
    tel_next_day["as_of"] = "2026-12-26"
    ev_quiet = evaluate_alerts(tel_next_day, rem_payload, lag_threshold=0.05)
    assert ev_quiet["should_notify"] is False

    # Case 4: failure/circuit-breaker alert
    ev_fail = evaluate_alerts(tel_next_day, rem_payload, failure_message="circuit breaker tripped")
    assert ev_fail["failure_triggered"] is True
    assert ev_fail["issues_to_notify"][0]["marker"] == FAILURE_ISSUE_MARKER

    # Case 5: PII inside failure_message fails closed
    with pytest.raises(PiiLeakError):
        evaluate_alerts(tel_next_day, failure_message="error from admin@example.gov.tw")


def test_hydrate_and_build_daily_gold_preserves_history_and_atomic_replace(tmp_path: Path) -> None:
    gold_dir, _, _ = _build_fixture_gold(tmp_path)
    hydrated_prev = tmp_path / "hydrated_prev"
    hydrated_curr = tmp_path / "hydrated_curr"

    h = hydrate_bronze_from_gold(gold_dir, hydrated_prev)
    assert h["datasets_count"] == 5
    assert h["active_resources_count"] == 2
    assert h["superseded_history_count"] == 1

    # Add a new dataset on 2026-12-26 and verify append-only history & cross-tz snapshot_from
    curr_ds = json.loads((hydrated_prev / "datasets.json").read_text(encoding="utf-8"))
    curr_res = json.loads((hydrated_prev / "resources.json").read_text(encoding="utf-8"))
    curr_ds.append(_dataset_row(7, org_name="數發部", tokens=500))
    curr_res.append(_resource_row(7, dataset_idx=7, digest=_hash("7"), tokens=500))
    _write_bronze(
        hydrated_curr,
        datasets=curr_ds,
        resources=curr_res,
        last_sync_at="2026-12-25T19:00:00Z",  # UTC still 2026-12-25, Taipei is 2026-12-26
    )

    out_gold = tmp_path / "daily_gold"
    report = build_daily_gold(
        prev_gold_dir=gold_dir,
        prev_bronze_dir=hydrated_prev,
        curr_bronze_dir=hydrated_curr,
        output_dir=out_gold,
        snapshot_date="2026-12-26",
    )
    assert report["valid"] is True
    assert report["as_of"] == "2026-12-26"

    chg_rows = pq.read_table(out_gold / "changes.parquet").to_pylist()
    intervals = {(r["snapshot_from"], r["snapshot_to"]) for r in chg_rows}
    assert ("2026-12-24", "2026-12-25") in intervals
    assert ("2026-12-25", "2026-12-26") in intervals

    res_rows = pq.read_table(out_gold / "resources.parquet").to_pylist()
    statuses = {r["rid"]: r["lifecycle_status"] for r in res_rows}
    # Historical superseded/removed rows from day 1 are preserved!
    assert statuses[_rid(1)] == "superseded"
    assert statuses[_rid(4)] == "removed"
    assert statuses[_rid(7)] == "active"

    # Same-day re-run must not add self-loop transitions
    same_day_out = tmp_path / "same_day"
    build_daily_gold(
        prev_gold_dir=gold_dir,
        prev_bronze_dir=hydrated_prev,
        curr_bronze_dir=hydrated_prev,
        output_dir=same_day_out,
        snapshot_date="2026-12-25",
    )
    same_chg = pq.read_table(same_day_out / "changes.parquet").to_pylist()
    assert all(r["snapshot_from"] != r["snapshot_to"] for r in same_chg)

    # Failure inside build_daily_gold must NOT overwrite existing output telemetry.json
    orig_tel = (out_gold / "telemetry.json").read_bytes()
    bad_bronze = tmp_path / "bad_bronze"
    bad_bronze.mkdir()
    (bad_bronze / "state.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(telemetry.TelemetryError):
        build_daily_gold(
            prev_gold_dir=gold_dir,
            prev_bronze_dir=hydrated_prev,
            curr_bronze_dir=bad_bronze,
            output_dir=out_gold,
        )
    assert (out_gold / "telemetry.json").read_bytes() == orig_tel


def test_cli_publish_subcommands_dry_run(tmp_path: Path) -> None:
    help_res = runner.invoke(app, ["publish", "--help"])
    assert help_res.exit_code == 0
    for cmd in (
        "removals",
        "compress-manifest",
        "hydrate-bronze",
        "build-daily",
        "hf",
        "git-branch",
        "check-alerts",
    ):
        assert cmd in help_res.output

    gold_dir, _, _ = _build_fixture_gold(tmp_path)
    rem_path = tmp_path / "publish" / REMOVALS_LOG_FILE

    r_rem = runner.invoke(
        app, ["publish", "removals", "--gold-dir", str(gold_dir), "--output", str(rem_path)]
    )
    assert r_rem.exit_code == 0
    assert "dataset_removed=1" in r_rem.output

    r_hf = runner.invoke(
        app,
        [
            "publish",
            "hf",
            "--gold-dir",
            str(gold_dir),
            "--removals-path",
            str(rem_path),
            "--dry-run",
        ],
    )
    assert r_hf.exit_code == 0
    assert "dry_run=True" in r_hf.output

    r_git = runner.invoke(
        app,
        [
            "publish",
            "git-branch",
            "--gold-dir",
            str(gold_dir),
            "--removals-path",
            str(rem_path),
            "--dry-run",
        ],
    )
    assert r_git.exit_code == 0
    assert "dry_run=True" in r_git.output

    r_alert = runner.invoke(
        app,
        [
            "publish",
            "check-alerts",
            "--telemetry-path",
            str(gold_dir / "telemetry.json"),
            "--removals-path",
            str(rem_path),
            "--dry-run",
        ],
    )
    assert r_alert.exit_code == 0
    assert "lag_triggered=True" in r_alert.output
