"""Fail-closed Hugging Face / GitHub branch publishers and daily carry-forward (TAI-693)."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from huggingface_hub import CommitOperationAdd, HfApi

from taic_pipe.bronze.catalog import SCHEMA_VERSION as BRONZE_SCHEMA_VERSION
from taic_pipe.gold import telemetry
from taic_pipe.pii import PiiLeakError, scan_public_record_for_pii
from taic_pipe.publish.alerts import HASH_ALIGNMENT_NOTE
from taic_pipe.publish.removals import REMOVALS_LOG_FILE, validate_removals_log

DEFAULT_HF_REPO_ID: Final[str] = "taiwaneval/taic-telemetry"
DEFAULT_TELEMETRY_BRANCH: Final[str] = "telemetry"
DEFAULT_MANIFEST_GZ_FILENAME: Final[str] = "local_snapshot_manifest.json.gz"
_PROTECTED_BRANCHES: Final[frozenset[str]] = frozenset({"main", "master"})

_MANIFEST_ALLOWED_TOP_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "generated_at",
        "latest_snapshot_id",
        "hash_algorithm",
        "snapshots",
        "files",
    }
)
_MANIFEST_ALLOWED_SNAPSHOT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "snapshot_id",
        "archive_filename",
        "snapshot_zip_sha256",
        "file_count",
        "uncompressed_bytes",
    }
)
_MANIFEST_ALLOWED_FILE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "snapshot_id",
        "snapshot_zip_sha256",
        "resource_key",
        "file_sha256",
        "content_sha256",
        "file_size_bytes",
        "parse_status",
        "hash",
        "sha1",
    }
)

GitRunner = Callable[[Sequence[str], Path], subprocess.CompletedProcess[str]]


class PublishError(RuntimeError):
    """Base error raised during publishing or carry-forward operations."""


class PublishValidationError(PublishError):
    """Raised when pre-publish validation or allow-list checks fail closed."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    scan_public_record_for_pii(payload)
    data = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n").encode(
        "utf-8"
    )
    _atomic_write_bytes(path, data)


def _validate_manifest_decoded(decoded: Any) -> int:
    files: Any
    if isinstance(decoded, list):
        files = decoded
    elif isinstance(decoded, Mapping):
        extra_top = sorted(set(decoded.keys()) - _MANIFEST_ALLOWED_TOP_KEYS)
        if extra_top:
            raise PublishValidationError(
                f"Non-allow-listed keys in local snapshot manifest: {extra_top}"
            )
        snapshots = decoded.get("snapshots")
        if snapshots is not None:
            if not isinstance(snapshots, list):
                raise PublishValidationError("Manifest 'snapshots' must be a list")
            for snap in snapshots:
                if not isinstance(snap, Mapping):
                    raise PublishValidationError("Manifest snapshot entries must be objects")
                extra_snap = sorted(set(snap.keys()) - _MANIFEST_ALLOWED_SNAPSHOT_KEYS)
                if extra_snap:
                    raise PublishValidationError(
                        f"Non-allow-listed keys in manifest snapshot entry: {extra_snap}"
                    )
        files = decoded.get("files")
        if not isinstance(files, list):
            raise PublishValidationError("Manifest object must contain a list under 'files'")
    else:
        raise PublishValidationError("Manifest must be a JSON object or array")

    for entry in files:
        if not isinstance(entry, Mapping):
            raise PublishValidationError("Manifest file entries must be objects")
        extra_file = sorted(set(entry.keys()) - _MANIFEST_ALLOWED_FILE_KEYS)
        if extra_file:
            raise PublishValidationError(
                f"Non-allow-listed keys in manifest file entry: {extra_file}"
            )
        raw_key = entry.get("resource_key")
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise PublishValidationError("Manifest file entry missing non-empty 'resource_key'")

    scan_public_record_for_pii(decoded)
    return len(files)


def compress_local_manifest(input_path: Path, output_path: Path) -> dict[str, Any]:
    """Validate zero-content allow-list + PII scan, then write deterministic ``.json.gz``."""
    raw_bytes = input_path.read_bytes()
    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PublishValidationError(
            f"Local manifest is not valid UTF-8 JSON: {input_path}"
        ) from exc

    file_count = _validate_manifest_decoded(decoded)

    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        gz.write(raw_bytes)
    gz_bytes = buf.getvalue()
    _atomic_write_bytes(output_path, gz_bytes)

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "raw_size_bytes": len(raw_bytes),
        "gz_size_bytes": len(gz_bytes),
        "compression_ratio": round(len(gz_bytes) / len(raw_bytes), 4) if raw_bytes else None,
        "raw_sha256": _sha256_bytes(raw_bytes),
        "gz_sha256": _sha256_bytes(gz_bytes),
        "file_count": file_count,
        "pii_scan": "passed",
    }


def validate_local_manifest_gz(gz_path: Path) -> dict[str, Any]:
    """Decompress and validate a zero-content ``.json.gz`` manifest before upload."""
    gz_bytes = gz_path.read_bytes()
    try:
        raw_bytes = gzip.decompress(gz_bytes)
    except (OSError, EOFError) as exc:
        raise PublishValidationError(f"Invalid gzip manifest: {gz_path}") from exc
    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PublishValidationError(
            f"Manifest inside gzip is not valid UTF-8 JSON: {gz_path}"
        ) from exc
    file_count = _validate_manifest_decoded(decoded)
    return {
        "valid": True,
        "raw_size_bytes": len(raw_bytes),
        "gz_size_bytes": len(gz_bytes),
        "raw_sha256": _sha256_bytes(raw_bytes),
        "gz_sha256": _sha256_bytes(gz_bytes),
        "file_count": file_count,
        "pii_scan": "passed",
    }


def _verify_bundle_and_removals(
    *,
    gold_dir: Path,
    removals_path: Path,
    expected_telemetry_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], bytes, bytes]:
    bundle_report = telemetry.validate_telemetry_bundle(
        gold_dir,
        expected_telemetry_sha256=expected_telemetry_sha256,
    )
    tel_bytes = (gold_dir / telemetry.TELEMETRY_FILE).read_bytes()
    tel_payload = json.loads(tel_bytes.decode("utf-8"))
    scan_public_record_for_pii(tel_payload)

    if not removals_path.exists():
        raise PublishValidationError(f"Missing removals log file: {removals_path}")
    rem_bytes = removals_path.read_bytes()
    try:
        rem_payload = json.loads(rem_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PublishValidationError(f"Invalid UTF-8 JSON in {removals_path}") from exc
    validate_removals_log(rem_payload)

    if rem_payload.get("as_of") != tel_payload.get("as_of"):
        raise PublishValidationError(
            f"removals_log.json as_of ({rem_payload.get('as_of')}) does not match "
            f"telemetry.json as_of ({tel_payload.get('as_of')})"
        )
    expected_changes_sha = tel_payload["artifacts"][telemetry.CHANGES_FILE]["sha256"]
    actual_changes_sha = rem_payload["sources"][telemetry.CHANGES_FILE]["sha256"]
    if actual_changes_sha != expected_changes_sha:
        raise PublishValidationError(
            "removals_log.json changes.parquet SHA-256 does not match telemetry.json artifacts"
        )
    return bundle_report, tel_payload, rem_payload, tel_bytes, rem_bytes


def render_hf_dataset_card(
    telemetry_payload: Mapping[str, Any],
    removals_payload: Mapping[str, Any],
    *,
    removals_size_bytes: int,
    removals_sha256: str,
    manifest_info: Mapping[str, Any] | None = None,
) -> str:
    """Render the public HF Dataset Card README.md for ``taiwaneval/taic-telemetry``."""
    as_of = str(telemetry_payload["as_of"])
    arts = telemetry_payload["artifacts"]
    den = telemetry_payload["denominators"]
    tel_sha = _sha256_bytes(
        (
            json.dumps(telemetry_payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
        ).encode("utf-8")
    )
    tel_size = len(
        (
            json.dumps(telemetry_payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
        ).encode("utf-8")
    )

    lines = [
        "---",
        "license: cc-by-4.0",
        "pretty_name: TAIC Telemetry",
        "tags:",
        "  - taiwan",
        "  - taic",
        "  - metadata",
        "  - telemetry",
        "  - catalog",
        "configs:",
        "  - config_name: datasets",
        "    data_files: datasets.parquet",
        "  - config_name: resources",
        "    data_files: resources.parquet",
        "  - config_name: changes",
        "    data_files: changes.parquet",
        "---",
        "",
        "# taiwaneval/taic-telemetry",
        "",
        "Public catalog telemetry for the Taiwan AI Corpus (TAIC), produced by "
        "[`taiwaneval/taic-medallion-pipeline`](https://github.com/taiwaneval/taic-medallion-pipeline).",
        "",
        f"## Published Artifacts (`as_of: {as_of}`)",
        "",
        "| File | Rows | Size (bytes) | SHA-256 |",
        "| --- | ---: | ---: | --- |",
    ]
    for name in telemetry.PARQUET_FILES:
        meta = arts[name]
        lines.append(
            f"| `{name}` | {meta['row_count']:,} | {meta['size_bytes']:,} | `{meta['sha256']}` |"
        )
    lines.append(f"| `{telemetry.TELEMETRY_FILE}` | — | {tel_size:,} | `{tel_sha}` |")
    lines.append(f"| `{REMOVALS_LOG_FILE}` | — | {removals_size_bytes:,} | `{removals_sha256}` |")
    if manifest_info is not None:
        lines.append(
            f"| `{DEFAULT_MANIFEST_GZ_FILENAME}` | {manifest_info['file_count']:,} | "
            f"{manifest_info['gz_size_bytes']:,} | `{manifest_info['gz_sha256']}` |"
        )

    rem_summary = removals_payload.get("summary", {})
    rem_counts = rem_summary.get("counts", {})
    lines.extend(
        [
            "",
            f"## Snapshot Summary (`as_of: {as_of}`)",
            "",
            f"- **Total datasets:** {den['datasets_total']:,} "
            f"(`{den['datasets_detail_ok']:,}` detail ok, "
            f"`{den['datasets_detail_error']:,}` upstream detail fetch errors retained in "
            "denominator with `NULL` `official_all_token_count`).",
            f"- **Active resources:** {den['resources_active']:,} "
            f"(`{den['resources_missing_json_path']:,}` missing `json_path`).",
            f"- **Official token sum:** `{den['official_all_token_count_sum']:,}` "
            f"(reconciled: `{den['token_sum_reconciled']}`).",
            f"- **Tracked removal log totals (observable snapshot absences only):** "
            f"`dataset_removed={rem_counts.get('dataset_removed', 0)}`, "
            f"`resource_removed={rem_counts.get('resource_removed', 0)}`, "
            f"`resource_superseded={rem_counts.get('resource_superseded', 0)}`, "
            f"`dataset_license_changed={rem_counts.get('dataset_license_changed', 0)}` "
            f"(separate `detail_fetch_errors={rem_summary.get('detail_fetch_errors_count', 0)}`).",
            "",
            "## Governance & Limitations",
            "",
            "- **Zero corpus content / zero PII:** Public metadata only. Every published artifact "
            "passes allow-listing, deterministic redaction, and fail-closed "
            "`scan_public_record_for_pii()` verification.",
            "- **Removal monitoring scope:** `removals_log.json` is projected from "
            "`changes.parquet` and reports observable snapshot absences only. "
            "No removal cause is inferred. `dataset.search.export` absences are tracked "
            "separately from `dataset.info` HTTP errors (`http_404` / `http_500`).",
            f"- **Manifest hash alignment note:** {HASH_ALIGNMENT_NOTE}",
            "- **`local_snapshot_manifest.json.gz`:** Contains resource IDs and SHA-256 hashes "
            "only (zero corpus text) so scheduled GitHub Actions runs can compute lag metrics "
            "against the public catalog.",
            "",
        ]
    )
    card = "\n".join(lines)
    scan_public_record_for_pii(card)
    return card


def publish_to_hf(
    *,
    gold_dir: Path,
    removals_path: Path,
    repo_id: str = DEFAULT_HF_REPO_ID,
    manifest_gz_path: Path | None = None,
    upload_manifest_gz: bool = True,
    token: str | None = None,
    hf_api: HfApi | None = None,
    dry_run: bool = False,
    expected_telemetry_sha256: str | None = None,
    commit_message: str | None = None,
) -> dict[str, Any]:
    """Validate all artifacts fail-closed and publish atomically to Hugging Face."""
    bundle_report, tel_payload, rem_payload, tel_bytes, rem_bytes = _verify_bundle_and_removals(
        gold_dir=gold_dir,
        removals_path=removals_path,
        expected_telemetry_sha256=expected_telemetry_sha256,
    )
    manifest_info: dict[str, Any] | None = None
    if manifest_gz_path is not None:
        manifest_info = validate_local_manifest_gz(manifest_gz_path)

    # Render card using exact serialized telemetry bytes hash/size inside README.
    card_text = render_hf_dataset_card(
        tel_payload,
        rem_payload,
        removals_size_bytes=len(rem_bytes),
        removals_sha256=_sha256_bytes(rem_bytes),
        manifest_info=manifest_info,
    )
    # Replace telemetry.json size/sha with exact file bytes on disk to avoid any re-format drift.
    re_tel_bytes = (
        json.dumps(tel_payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    ).encode("utf-8")
    if re_tel_bytes != tel_bytes:
        card_text = card_text.replace(
            f"| `{telemetry.TELEMETRY_FILE}` | — | {len(re_tel_bytes):,} | "
            f"`{_sha256_bytes(re_tel_bytes)}` |",
            f"| `{telemetry.TELEMETRY_FILE}` | — | {len(tel_bytes):,} | "
            f"`{_sha256_bytes(tel_bytes)}` |",
        )
    scan_public_record_for_pii(card_text)

    planned_files = [
        *telemetry.PARQUET_FILES,
        telemetry.TELEMETRY_FILE,
        REMOVALS_LOG_FILE,
        "README.md",
    ]
    if manifest_gz_path is not None and upload_manifest_gz:
        planned_files.append(DEFAULT_MANIFEST_GZ_FILENAME)

    if dry_run:
        return {
            "dry_run": True,
            "repo_id": repo_id,
            "as_of": tel_payload["as_of"],
            "planned_files": planned_files,
            "telemetry_sha256": bundle_report["telemetry_sha256"],
            "removals_sha256": _sha256_bytes(rem_bytes),
            "manifest_gz": manifest_info,
        }

    operations: list[CommitOperationAdd] = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(gold_dir / name))
        for name in telemetry.PARQUET_FILES
    ]
    operations.append(
        CommitOperationAdd(path_in_repo=telemetry.TELEMETRY_FILE, path_or_fileobj=tel_bytes)
    )
    operations.append(CommitOperationAdd(path_in_repo=REMOVALS_LOG_FILE, path_or_fileobj=rem_bytes))
    operations.append(
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_text.encode("utf-8"))
    )
    if manifest_gz_path is not None and upload_manifest_gz:
        operations.append(
            CommitOperationAdd(
                path_in_repo=DEFAULT_MANIFEST_GZ_FILENAME,
                path_or_fileobj=str(manifest_gz_path),
            )
        )

    api = hf_api if hf_api is not None else HfApi()
    effective_token = token if token is not None else (os.environ.get("HF_TOKEN") or None)
    msg = commit_message or f"chore(telemetry): publish as_of {tel_payload['as_of']} (TAI-693)"
    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message=msg,
        token=effective_token,
    )
    return {
        "dry_run": False,
        "repo_id": repo_id,
        "as_of": tel_payload["as_of"],
        "committed_files": planned_files,
        "telemetry_sha256": bundle_report["telemetry_sha256"],
        "removals_sha256": _sha256_bytes(rem_bytes),
        "commit_url": getattr(commit_info, "commit_url", None),
        "manifest_gz": manifest_info,
    }


def _default_git_runner(cmd: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_git(runner: GitRunner, cmd: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    result = runner(cmd, cwd)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise PublishError(f"git command failed ({' '.join(cmd)}): {detail}")
    return result


def publish_to_git_branch(
    *,
    gold_dir: Path,
    removals_path: Path,
    repo_dir: Path = Path("."),
    branch: str = DEFAULT_TELEMETRY_BRANCH,
    remote: str = "origin",
    dry_run: bool = False,
    push: bool = True,
    git_runner: GitRunner | None = None,
    expected_telemetry_sha256: str | None = None,
    commit_message: str | None = None,
) -> dict[str, Any]:
    """Validate artifacts fail-closed and publish JSON files to the ``telemetry`` branch."""
    if branch.strip() in _PROTECTED_BRANCHES:
        raise PublishValidationError(
            f"Refusing to publish telemetry directly to protected branch {branch!r}"
        )

    bundle_report, tel_payload, _, tel_bytes, rem_bytes = _verify_bundle_and_removals(
        gold_dir=gold_dir,
        removals_path=removals_path,
        expected_telemetry_sha256=expected_telemetry_sha256,
    )
    planned_files = [telemetry.TELEMETRY_FILE, REMOVALS_LOG_FILE]

    if dry_run:
        return {
            "dry_run": True,
            "branch": branch,
            "remote": remote,
            "as_of": tel_payload["as_of"],
            "planned_files": planned_files,
            "telemetry_sha256": bundle_report["telemetry_sha256"],
            "removals_sha256": _sha256_bytes(rem_bytes),
            "pushed": False,
        }

    runner = git_runner if git_runner is not None else _default_git_runner
    worktree_root = Path(tempfile.mkdtemp(prefix="taic-telemetry-wt-"))
    wt_dir = worktree_root / "branch"
    added_worktree = False
    try:
        # Try fetching the target branch from remote if pushing or branch missing locally.
        if push:
            _run_git(runner, ["git", "fetch", remote, branch], repo_dir)
            branch_ref = f"{remote}/{branch}"
            _run_git(
                runner, ["git", "worktree", "add", "--detach", str(wt_dir), branch_ref], repo_dir
            )
        else:
            _run_git(runner, ["git", "worktree", "add", "--detach", str(wt_dir), branch], repo_dir)
        added_worktree = True

        _atomic_write_bytes(wt_dir / telemetry.TELEMETRY_FILE, tel_bytes)
        _atomic_write_bytes(wt_dir / REMOVALS_LOG_FILE, rem_bytes)
        _run_git(runner, ["git", "add", telemetry.TELEMETRY_FILE, REMOVALS_LOG_FILE], wt_dir)

        diff_check = runner(["git", "diff", "--cached", "--quiet"], wt_dir)
        if diff_check.returncode == 0:
            return {
                "dry_run": False,
                "branch": branch,
                "remote": remote,
                "as_of": tel_payload["as_of"],
                "changed": False,
                "pushed": False,
                "telemetry_sha256": bundle_report["telemetry_sha256"],
                "removals_sha256": _sha256_bytes(rem_bytes),
            }
        if diff_check.returncode != 1:
            detail = (diff_check.stderr or diff_check.stdout or "").strip()
            raise PublishError(f"git diff --cached --quiet failed: {detail}")

        msg = commit_message or (
            f"chore(telemetry): publish telemetry.json and removals_log.json "
            f"(as_of {tel_payload['as_of']}, TAI-693)"
        )
        _run_git(runner, ["git", "commit", "-m", msg], wt_dir)

        if push:
            _run_git(runner, ["git", "push", remote, f"HEAD:refs/heads/{branch}"], wt_dir)

        return {
            "dry_run": False,
            "branch": branch,
            "remote": remote,
            "as_of": tel_payload["as_of"],
            "changed": True,
            "pushed": push,
            "telemetry_sha256": bundle_report["telemetry_sha256"],
            "removals_sha256": _sha256_bytes(rem_bytes),
        }
    finally:
        if added_worktree:
            runner(["git", "worktree", "remove", "--force", str(wt_dir)], repo_dir)
        shutil.rmtree(worktree_root, ignore_errors=True)


def hydrate_bronze_from_gold(gold_dir: Path, bronze_dir: Path) -> dict[str, Any]:
    """Reconstruct sanitized bronze state files from a validated gold bundle.

    Enables stateless GitHub Actions runners to resume incremental catalog sync
    using only the public HF ``taiwaneval/taic-telemetry`` artifacts (no GitHub
    cache expiry dependency).
    """
    telemetry.validate_telemetry_bundle(gold_dir)
    tel = json.loads((gold_dir / telemetry.TELEMETRY_FILE).read_text(encoding="utf-8"))
    ds_rows = pq.read_table(gold_dir / telemetry.DATASETS_FILE).to_pylist()
    res_rows = pq.read_table(gold_dir / telemetry.RESOURCES_FILE).to_pylist()
    chg_rows = pq.read_table(gold_dir / telemetry.CHANGES_FILE).to_pylist()

    datasets_out: list[dict[str, Any]] = []
    for row in sorted(ds_rows, key=lambda r: str(r["pid"])):
        rec = dict(row)
        rec.pop("snapshot_date", None)
        rec.pop("snapshot_at", None)
        rec.pop("data_completeness", None)
        rec["export_size_raw"] = None
        datasets_out.append(rec)

    active_resources_out: list[dict[str, Any]] = []
    superseded_history: dict[str, dict[str, Any]] = {}
    for row in sorted(res_rows, key=lambda r: (str(r["pid"]), str(r["rid"]))):
        status = row.get("lifecycle_status")
        if status == "active":
            rec = dict(row)
            rec.pop("snapshot_date", None)
            rec.pop("lifecycle_status", None)
            rec.pop("superseded_by_rid", None)
            active_resources_out.append(rec)
        elif status == "superseded" and row.get("superseded_by_rid"):
            old_rid = str(row["rid"])
            superseded_history[old_rid] = {
                "old_rid": old_rid,
                "old_resource_key": row.get("resource_key"),
                "old_pid": row.get("pid"),
                "superseded_by_rid": str(row["superseded_by_rid"]),
                "hash": row.get("hash"),
                "detected_at": str(row.get("snapshot_date") or tel["as_of"]),
            }

    for chg in chg_rows:
        if chg.get("event_type") == "resource_superseded" and chg.get("rid"):
            old_rid = str(chg["rid"])
            if old_rid not in superseded_history and chg.get("superseded_by_rid"):
                superseded_history[old_rid] = {
                    "old_rid": old_rid,
                    "old_resource_key": chg.get("resource_key"),
                    "old_pid": chg.get("pid"),
                    "superseded_by_rid": str(chg["superseded_by_rid"]),
                    "hash": chg.get("before_hash"),
                    "detected_at": str(chg.get("snapshot_to") or tel["as_of"]),
                }

    detail_ok = sum(1 for d in datasets_out if d.get("detail_fetch_status") == "ok")
    detail_err = sum(1 for d in datasets_out if d.get("detail_fetch_status") == "error")
    detail_pending = sum(1 for d in datasets_out if d.get("detail_fetch_status") == "pending")
    provenance = tel.get("provenance") or {}
    last_sync_at = str(tel["last_sync_at"])
    export_sha256 = str(provenance.get("export_sha256") or "")

    state_payload: dict[str, Any] = {
        "schema_version": BRONZE_SCHEMA_VERSION,
        "last_sync_at": last_sync_at,
        "last_successful_export_at": last_sync_at,
        "export_sha256": export_sha256,
        "export_record_count": len(datasets_out),
        "detail_fetched_count": detail_ok,
        "detail_error_count": detail_err,
        "detail_pending_count": detail_pending,
        "resource_count": len(active_resources_out),
        "info_requests_made": 0,
        "info_succeeded_this_run": 0,
        "info_failed_this_run": 0,
        "is_initial_snapshot": False,
        "diff_counts": {
            "datasets_added": 0,
            "datasets_removed": 0,
            "datasets_license_changed": 0,
            "datasets_metadata_updated": 0,
            "resources_added": 0,
            "resources_removed": 0,
            "resources_content_changed": 0,
            "resources_superseded": 0,
        },
        "local_lag": tel.get("local_lag"),
    }

    _atomic_write_json(bronze_dir / "datasets.json", datasets_out)
    _atomic_write_json(bronze_dir / "resources.json", active_resources_out)
    _atomic_write_json(bronze_dir / "superseded_history.json", superseded_history)
    _atomic_write_json(bronze_dir / "diff.json", {"is_initial_snapshot": False, "counts": {}})
    _atomic_write_json(bronze_dir / "state.json", state_payload)
    return {
        "as_of": tel["as_of"],
        "datasets_count": len(datasets_out),
        "active_resources_count": len(active_resources_out),
        "superseded_history_count": len(superseded_history),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_parquet(table: pa.Table, path: Path) -> dict[str, Any]:
    pq.write_table(table, path, compression="zstd", use_dictionary=True)
    return {
        "row_count": table.num_rows,
        "size_bytes": path.stat().st_size,
        "sha256": _file_sha256(path),
    }


def _table_from_rows(rows: Sequence[Mapping[str, Any]], schema: pa.Schema) -> pa.Table:
    columns: dict[str, pa.Array[Any]] = {
        field.name: pa.array([row.get(field.name) for row in rows], type=field.type)
        for field in schema
    }
    return pa.table(columns, schema=schema)


def build_daily_gold(
    *,
    prev_gold_dir: Path,
    prev_bronze_dir: Path,
    curr_bronze_dir: Path,
    output_dir: Path,
    local_manifest_path: Path | None = None,
    snapshot_date: str | None = None,
) -> dict[str, Any]:
    """Carry forward historical gold tables while appending a new daily bronze diff."""
    telemetry.validate_telemetry_bundle(prev_gold_dir)
    prev_tel = json.loads((prev_gold_dir / telemetry.TELEMETRY_FILE).read_text(encoding="utf-8"))
    prev_as_of = str(prev_tel["as_of"])
    prev_res_rows = pq.read_table(prev_gold_dir / telemetry.RESOURCES_FILE).to_pylist()
    prev_chg_rows = pq.read_table(prev_gold_dir / telemetry.CHANGES_FILE).to_pylist()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(dir=output_dir.parent, prefix=".taic-daily-gold-"))
    try:
        new_gold_dir = work_root / "new_gold"
        stage_dir = work_root / "stage"
        stage_dir.mkdir(parents=True, exist_ok=True)

        telemetry.build_telemetry(
            bronze_dir=curr_bronze_dir,
            previous_bronze_dir=prev_bronze_dir,
            local_manifest_path=local_manifest_path,
            snapshot_date=snapshot_date,
            output_dir=new_gold_dir,
        )
        new_tel = json.loads((new_gold_dir / telemetry.TELEMETRY_FILE).read_text(encoding="utf-8"))
        new_as_of = str(new_tel["as_of"])

        ds_table = pq.read_table(new_gold_dir / telemetry.DATASETS_FILE)
        new_res_rows = pq.read_table(new_gold_dir / telemetry.RESOURCES_FILE).to_pylist()
        new_chg_rows = pq.read_table(new_gold_dir / telemetry.CHANGES_FILE).to_pylist()

        # Preserve prior historical superseded/removed rows unless re-activated/updated by new_gold.
        merged_res: dict[str, dict[str, Any]] = {}
        for row in prev_res_rows:
            if row.get("lifecycle_status") != "active":
                merged_res[str(row["rid"])] = dict(row)
        for row in new_res_rows:
            merged_res[str(row["rid"])] = dict(row)
        sorted_res = [
            merged_res[rid]
            for rid in sorted(merged_res, key=lambda r: (str(merged_res[r]["pid"]), r))
        ]
        res_table = _table_from_rows(sorted_res, telemetry.RESOURCES_SCHEMA)

        # Append-only changes.parquet; never append same-day self-loop transitions.
        merged_chg: dict[str, dict[str, Any]] = {
            str(row["change_id"]): dict(row)
            for row in prev_chg_rows
            if row.get("snapshot_from") != row.get("snapshot_to")
        }
        if new_as_of > prev_as_of:
            for row in new_chg_rows:
                rec = dict(row)
                if rec.get("snapshot_from") != prev_as_of:
                    rec["snapshot_from"] = prev_as_of
                    cid_raw = (
                        f"{rec['snapshot_from']}|{rec['snapshot_to']}|"
                        f"{rec['entity_type']}|{rec['entity_id']}|{rec['event_type']}"
                    )
                    rec["change_id"] = _sha256_bytes(cid_raw.encode("utf-8"))
                if rec.get("snapshot_from") != rec.get("snapshot_to"):
                    merged_chg[str(rec["change_id"])] = rec
        sorted_chg = sorted(
            merged_chg.values(),
            key=lambda r: (
                str(r["snapshot_from"]),
                str(r["snapshot_to"]),
                str(r["entity_type"]),
                str(r["event_type"]),
                str(r["entity_id"]),
            ),
        )
        chg_table = _table_from_rows(sorted_chg, telemetry.CHANGES_SCHEMA)

        artifacts = {
            telemetry.DATASETS_FILE: _write_parquet(ds_table, stage_dir / telemetry.DATASETS_FILE),
            telemetry.RESOURCES_FILE: _write_parquet(
                res_table, stage_dir / telemetry.RESOURCES_FILE
            ),
            telemetry.CHANGES_FILE: _write_parquet(chg_table, stage_dir / telemetry.CHANGES_FILE),
        }

        prev_sources = [
            dict(src)
            for src in (prev_tel.get("provenance", {}).get("sources") or [])
            if isinstance(src, Mapping) and src.get("source_name") != "bronze/catalog"
        ]
        curr_sources = [
            dict(src)
            for src in (new_tel.get("provenance", {}).get("sources") or [])
            if isinstance(src, Mapping) and src.get("source_name") == "bronze/catalog"
        ]
        provenance = {
            "export_sha256": new_tel.get("provenance", {}).get("export_sha256"),
            "sources": prev_sources + curr_sources,
        }

        tel_payload = telemetry.project_telemetry_from_tables(
            datasets_table=pq.read_table(stage_dir / telemetry.DATASETS_FILE),
            resources_table=pq.read_table(stage_dir / telemetry.RESOURCES_FILE),
            changes_table=pq.read_table(stage_dir / telemetry.CHANGES_FILE),
            artifacts=artifacts,
            provenance=provenance,
            historical_context=prev_tel.get("historical_context"),
            local_lag=new_tel.get("local_lag"),
            limitations=prev_tel.get("limitations"),
        )
        scan_public_record_for_pii(tel_payload)
        tel_bytes = (
            json.dumps(tel_payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
        ).encode("utf-8")
        if len(tel_bytes) >= telemetry.MAX_TELEMETRY_BYTES:
            raise PublishValidationError(
                f"{telemetry.TELEMETRY_FILE} size {len(tel_bytes)} exceeds limit "
                f"(< {telemetry.MAX_TELEMETRY_BYTES})"
            )
        (stage_dir / telemetry.TELEMETRY_FILE).write_bytes(tel_bytes)

        report = telemetry.validate_telemetry_bundle(stage_dir)

        output_dir.mkdir(parents=True, exist_ok=True)
        for name in (*telemetry.PARQUET_FILES, telemetry.TELEMETRY_FILE):
            os.replace(stage_dir / name, output_dir / name)
        return report
    except PiiLeakError:
        raise
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
