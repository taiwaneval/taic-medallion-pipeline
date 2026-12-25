"""Historical backfill, 3 public Parquet tables, and telemetry.json (TAI-690).

Builds exactly four validated public artifacts from sanitized bronze catalog
state and optional historical snapshots (2026-07-26 and 2026-10-11):
1. ``datasets.parquet`` (PK ``pid``): latest dataset snapshot metadata.
2. ``resources.parquet`` (PK ``rid``): active and historically superseded/removed resources.
3. ``changes.parquet`` (append-only): cross-snapshot change events.
4. ``telemetry.json`` (< 200 KB): deterministically projected from the 3 Parquet tables.

``sync_status.json`` and ``batches/<date>.json`` are intentionally omitted per
the 2026-12-25 simplification decision. All writes stage in a temporary
directory and pass fail-closed validation (row counts, SHA-256, schema,
reconciliation, and PII scan) before replacing any prior output.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from taic_pipe.bronze.catalog import (
    DEFAULT_STATE_DIR,
    coerce_optional_int,
    compute_local_lag,
    extract_resource_key,
    parse_php_datetime,
)
from taic_pipe.pii import PiiLeakError, redact_text, scan_public_record_for_pii
from taic_pipe.rights import classify_license

SCHEMA_VERSION: Final[int] = 1
MAX_TELEMETRY_BYTES: Final[int] = 200_000
MAX_TOP_ORGANIZATIONS: Final[int] = 100
DEFAULT_OUTPUT_DIR: Final[Path] = Path("data/gold/telemetry")
DEFAULT_JUL_SNAPSHOT_DATE: Final[str] = "2026-07-26"
DEFAULT_OCT_SNAPSHOT_DATE: Final[str] = "2026-10-11"

DATASETS_FILE: Final[str] = "datasets.parquet"
RESOURCES_FILE: Final[str] = "resources.parquet"
CHANGES_FILE: Final[str] = "changes.parquet"
TELEMETRY_FILE: Final[str] = "telemetry.json"
PARQUET_FILES: Final[tuple[str, ...]] = (DATASETS_FILE, RESOURCES_FILE, CHANGES_FILE)
EXPECTED_BUNDLE_FILES: Final[frozenset[str]] = frozenset((*PARQUET_FILES, TELEMETRY_FILE))

VALID_LICENSE_CATEGORIES: Final[frozenset[str]] = frozenset(
    {
        "ogdl-1.0",
        "taic-sovereign-only",
        "cc-nd",
        "cc-other",
        "odc-odbl",
        "odc-other",
        "unknown",
    }
)

_FORBIDDEN_KEY_PREFIXES: Final[tuple[str, ...]] = ("author", "maintainer", "contact")
_FORBIDDEN_KEY_EXACT: Final[frozenset[str]] = frozenset(
    {
        "notes",
        "note",
        "queue_error_msg",
        "email",
        "phone",
        "tel",
        "mobile",
        "id_number",
    }
)

DATASETS_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("pid", pa.string(), nullable=False),
        pa.field("snapshot_date", pa.string(), nullable=False),
        pa.field("snapshot_at", pa.string(), nullable=False),
        pa.field("title", pa.string(), nullable=True),
        pa.field("description", pa.string(), nullable=True),
        pa.field("keywords", pa.string(), nullable=True),
        pa.field("org_name", pa.string(), nullable=True),
        pa.field("gov_type", pa.string(), nullable=True),
        pa.field("license_id", pa.string(), nullable=True),
        pa.field("license_name", pa.string(), nullable=True),
        pa.field("license_effective_date", pa.string(), nullable=True),
        pa.field("od_type", pa.string(), nullable=True),
        pa.field("export_license_name", pa.string(), nullable=True),
        pa.field("export_od_type", pa.string(), nullable=True),
        pa.field("license_category", pa.string(), nullable=False),
        pa.field("allow_public", pa.bool_(), nullable=False),
        pa.field("application_tag", pa.string(), nullable=True),
        pa.field("language_tag", pa.string(), nullable=True),
        pa.field("textual_tag", pa.string(), nullable=True),
        pa.field("release_year_start", pa.string(), nullable=True),
        pa.field("release_year_end", pa.string(), nullable=True),
        pa.field("coverage_temporal_start", pa.string(), nullable=True),
        pa.field("coverage_temporal_end", pa.string(), nullable=True),
        pa.field("coverage_spatial", pa.string(), nullable=True),
        pa.field("export_size_bytes", pa.int64(), nullable=True),
        pa.field("all_size", pa.int64(), nullable=True),
        pa.field("official_all_token_count", pa.int64(), nullable=True),
        pa.field("resource_count", pa.int64(), nullable=False),
        pa.field("created", pa.string(), nullable=True),
        pa.field("changed", pa.string(), nullable=True),
        pa.field("metadata_changed", pa.string(), nullable=True),
        pa.field("export_created_at", pa.string(), nullable=True),
        pa.field("export_modified_at", pa.string(), nullable=True),
        pa.field("detail_fetch_status", pa.string(), nullable=False),
        pa.field("detail_fetch_error", pa.string(), nullable=True),
        pa.field("detail_fetched_at", pa.string(), nullable=True),
        pa.field("data_completeness", pa.string(), nullable=False),
        pa.field("url", pa.string(), nullable=True),
    ]
)

RESOURCES_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("rid", pa.string(), nullable=False),
        pa.field("resource_key", pa.string(), nullable=True),
        pa.field("pid", pa.string(), nullable=False),
        pa.field("snapshot_date", pa.string(), nullable=False),
        pa.field("name", pa.string(), nullable=True),
        pa.field("description", pa.string(), nullable=True),
        pa.field("file_format", pa.string(), nullable=True),
        pa.field("size", pa.int64(), nullable=True),
        pa.field("hash", pa.string(), nullable=True),
        pa.field("json_path", pa.string(), nullable=True),
        pa.field("json_size", pa.int64(), nullable=True),
        pa.field("official_token_count", pa.int64(), nullable=True),
        pa.field("queue_status", pa.string(), nullable=True),
        pa.field("queue_retry_count", pa.int64(), nullable=True),
        pa.field("lifecycle_status", pa.string(), nullable=False),
        pa.field("superseded_by_rid", pa.string(), nullable=True),
        pa.field("license_category", pa.string(), nullable=False),
        pa.field("allow_public", pa.bool_(), nullable=False),
        pa.field("created", pa.string(), nullable=True),
        pa.field("changed", pa.string(), nullable=True),
        pa.field("metadata_changed", pa.string(), nullable=True),
        pa.field("last_modified", pa.string(), nullable=True),
        pa.field("url", pa.string(), nullable=True),
    ]
)

CHANGES_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("change_id", pa.string(), nullable=False),
        pa.field("snapshot_from", pa.string(), nullable=False),
        pa.field("snapshot_to", pa.string(), nullable=False),
        pa.field("snapshot_from_at", pa.string(), nullable=True),
        pa.field("snapshot_to_at", pa.string(), nullable=True),
        pa.field("snapshot_from_completeness", pa.string(), nullable=False),
        pa.field("snapshot_to_completeness", pa.string(), nullable=False),
        pa.field("comparability", pa.string(), nullable=False),
        pa.field("entity_type", pa.string(), nullable=False),
        pa.field("entity_id", pa.string(), nullable=False),
        pa.field("pid", pa.string(), nullable=False),
        pa.field("rid", pa.string(), nullable=True),
        pa.field("resource_key", pa.string(), nullable=True),
        pa.field("event_type", pa.string(), nullable=False),
        pa.field("changed_fields", pa.string(), nullable=True),
        pa.field("before_license_category", pa.string(), nullable=True),
        pa.field("after_license_category", pa.string(), nullable=True),
        pa.field("before_allow_public", pa.bool_(), nullable=True),
        pa.field("after_allow_public", pa.bool_(), nullable=True),
        pa.field("before_od_type", pa.string(), nullable=True),
        pa.field("after_od_type", pa.string(), nullable=True),
        pa.field("before_all_size", pa.int64(), nullable=True),
        pa.field("after_all_size", pa.int64(), nullable=True),
        pa.field("before_official_token_count", pa.int64(), nullable=True),
        pa.field("after_official_token_count", pa.int64(), nullable=True),
        pa.field("before_hash", pa.string(), nullable=True),
        pa.field("after_hash", pa.string(), nullable=True),
        pa.field("superseded_by_rid", pa.string(), nullable=True),
        pa.field("org_name", pa.string(), nullable=True),
    ]
)

_TABLE_SCHEMAS: Final[dict[str, pa.Schema]] = {
    DATASETS_FILE: DATASETS_SCHEMA,
    RESOURCES_FILE: RESOURCES_SCHEMA,
    CHANGES_FILE: CHANGES_SCHEMA,
}

_RESOURCE_CONTENT_FIELDS: Final[tuple[str, ...]] = (
    "hash",
    "json_size",
    "official_token_count",
    "size",
)

_CHANGE_EVENT_TYPES: Final[tuple[str, ...]] = (
    "dataset_added",
    "dataset_removed",
    "dataset_license_changed",
    "dataset_metadata_updated",
    "resource_added",
    "resource_removed",
    "resource_content_changed",
    "resource_superseded",
)

_DEFAULT_LIMITATIONS: Final[list[str]] = [
    (
        "The 2026-07-26 dataset-level file (candidate-sources.json) covers only "
        "non-sovereign-only candidate licenses (1,532 of 5,547 datasets); full-site "
        "totals come from census-aggregates.json."
    ),
    (
        "The 2026-10-11 snapshot (taic-catalog-full.json) has full dataset rows but "
        "no resource list or official token counts; missing fields remain NULL."
    ),
    (
        "Datasets whose dataset.info request failed (for example upstream http_404) "
        "remain in the denominator with NULL official_all_token_count."
    ),
    (
        "official_token_count and official_all_token_count reflect TAIC API values, "
        "not locally recomputed token counts."
    ),
    (
        "Free-text fields pass allow-listing, deterministic PII redaction, and "
        "fail-closed scanning; zero corpus text, excerpts, or contact details are published."
    ),
]

_PROVENANCE_SECTIONS: Final[tuple[str, ...]] = (
    "as_of",
    "last_sync_at",
    "denominators",
    "rights_distribution",
    "gov_type_distribution",
    "file_format_distribution",
    "queue_status_distribution",
    "organizations",
    "time_series",
    "changes_summary",
)


class TelemetryError(RuntimeError):
    """Base error raised while building or validating public telemetry artifacts."""


class TelemetryValidationError(TelemetryError):
    """Raised when pre-publish telemetry validation detects tampering or inconsistency."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _share(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _normalize_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_hash(value: Any) -> str | None:
    text = _normalize_optional_str(value)
    return text.lower() if text is not None else None


def _normalize_tag_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if item is not None and str(item).strip()]
        if not items:
            return None
        if len(items) == 1:
            return items[0]
        return "; ".join(items)
    text = str(value).strip()
    return text or None


def _normalize_text_keep_empty(value: Any, *, redact: bool) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return redact_text(text) if redact else text


def _normalize_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    return parse_php_datetime(value)


def _completeness_for_dataset(status: str) -> str:
    if status == "ok":
        return "full_detail"
    if status == "error":
        return "export_only_detail_error"
    return "export_only_pending"


def _make_change_id(
    snapshot_from: str,
    snapshot_to: str,
    entity_type: str,
    entity_id: str,
    event_type: str,
) -> str:
    raw = f"{snapshot_from}|{snapshot_to}|{entity_type}|{entity_id}|{event_type}"
    # Use the full 64-char SHA-256 hex digest so pii.py's digest masking
    # protects digit substrings from false-positive phone matches.
    return _sha256_bytes(raw.encode("utf-8"))


def _load_json_with_sha256(path: Path) -> tuple[Any, str]:
    raw = path.read_bytes()
    sha256 = _sha256_bytes(raw)
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TelemetryError(f"Invalid UTF-8 JSON file: {path.name}") from exc
    return decoded, sha256


def _load_jul_snapshot(
    census_path: Path,
    candidates_path: Path,
    *,
    snapshot_date: str = DEFAULT_JUL_SNAPSHOT_DATE,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    census_raw, census_sha = _load_json_with_sha256(census_path)
    cand_raw, cand_sha = _load_json_with_sha256(candidates_path)
    if not isinstance(census_raw, Mapping) or not isinstance(cand_raw, Mapping):
        raise TelemetryError("2026-07-26 census and candidate inputs must be JSON objects")

    candidates_list = cand_raw.get("candidates")
    if not isinstance(candidates_list, list):
        raise TelemetryError("2026-07-26 candidate-sources.json missing 'candidates' list")

    snapshot_at = _normalize_timestamp(census_raw.get("retrieved_at"))
    datasets: dict[str, dict[str, Any]] = {}
    covered_license_ids: set[str] = set()
    cand_cat_counts: Counter[str] = Counter()
    cand_tokens = 0
    cand_resources = 0

    for raw in candidates_list:
        if not isinstance(raw, Mapping):
            raise TelemetryError("2026-07-26 candidate entry must be an object")
        pid_raw = _normalize_optional_str(raw.get("pid"))
        if pid_raw is None:
            raise TelemetryError("2026-07-26 candidate entry missing 'pid'")
        pid = pid_raw.lower()
        license_id = _normalize_optional_str(raw.get("license_id"))
        if license_id is not None:
            license_id = license_id.lower()
            covered_license_ids.add(license_id)
        license_name = _normalize_optional_str(raw.get("license_name"))
        od_type = _normalize_optional_str(raw.get("od_type"))
        rights = classify_license(license_name=license_name, license_id=license_id, od_type=od_type)

        all_size = coerce_optional_int(raw.get("all_size"))
        tokens = coerce_optional_int(raw.get("all_token_count"))
        res_count = coerce_optional_int(raw.get("resource_count"))
        if tokens is not None:
            cand_tokens += tokens
        if res_count is not None:
            cand_resources += res_count
        cand_cat_counts[rights.license_category] += 1

        record: dict[str, Any] = {
            "pid": pid,
            "title": _normalize_text_keep_empty(raw.get("title"), redact=True),
            "description": None,
            "org_name": _normalize_text_keep_empty(raw.get("org_name"), redact=True),
            "gov_type": _normalize_optional_str(raw.get("gov_type")),
            "license_id": license_id,
            "license_name": license_name,
            "od_type": od_type,
            "license_category": rights.license_category,
            "allow_public": rights.allow_public,
            "all_size": all_size,
            "official_all_token_count": tokens,
            "resource_count": res_count,
            "created": _normalize_timestamp(raw.get("created")),
            "changed": _normalize_timestamp(raw.get("changed")),
            "metadata_changed": _normalize_timestamp(raw.get("metadata_changed")),
            "detail_fetch_status": "ok",
            "has_description": False,
        }
        scan_public_record_for_pii(record)
        datasets[pid] = record

    licences = census_raw.get("licences")
    if not isinstance(licences, list):
        raise TelemetryError("2026-07-26 census-aggregates.json missing 'licences' list")

    uncovered_license_ids: set[str] = set()
    uncovered_counts: Counter[str] = Counter()
    covered_census_counts: Counter[str] = Counter()
    census_bytes = 0
    census_total = 0

    for entry in licences:
        if not isinstance(entry, Mapping):
            raise TelemetryError("2026-07-26 census licence entry must be an object")
        lic_id_raw = _normalize_optional_str(entry.get("license_id"))
        lic_id = lic_id_raw.lower() if lic_id_raw is not None else None
        lic_name = _normalize_optional_str(entry.get("license_name"))
        od_map = entry.get("od_type")
        od_hint: str | None = None
        if isinstance(od_map, Mapping):
            if od_map.get("Y") and not od_map.get("N"):
                od_hint = "Y"
            elif od_map.get("N") and not od_map.get("Y"):
                od_hint = "N"
        rights = classify_license(license_name=lic_name, license_id=lic_id, od_type=od_hint)
        ds_count = coerce_optional_int(entry.get("datasets")) or 0
        byte_count = coerce_optional_int(entry.get("bytes")) or 0
        census_total += ds_count
        census_bytes += byte_count
        if lic_id is not None and lic_id in covered_license_ids:
            covered_census_counts[rights.license_category] += ds_count
        else:
            if lic_id is not None:
                uncovered_license_ids.add(lic_id)
            uncovered_counts[rights.license_category] += ds_count

    datasets_collected = coerce_optional_int(census_raw.get("datasets_collected"))
    if datasets_collected is not None and datasets_collected != census_total:
        raise TelemetryError(
            f"2026-07-26 census mismatch: datasets_collected={datasets_collected} "
            f"vs licence sum={census_total}"
        )
    if dict(covered_census_counts) != dict(cand_cat_counts):
        raise TelemetryError(
            "2026-07-26 candidate-sources.json does not match covered license totals "
            "in census-aggregates.json"
        )

    meta: dict[str, Any] = {
        "snapshot_date": snapshot_date,
        "snapshot_at": snapshot_at,
        "completeness": "partial_candidate_subset",
        "uncovered_license_ids": uncovered_license_ids,
        "census_overlay": {
            "snapshot_date": snapshot_date,
            "datasets_total": census_total,
            "all_size_bytes": census_bytes,
            "uncovered_license_counts": dict(sorted(uncovered_counts.items())),
            "candidate_subset_official_all_token_count": cand_tokens,
            "candidate_subset_resource_count": cand_resources,
        },
    }
    sources = [
        {
            "snapshot_date": snapshot_date,
            "source_name": "census-aggregates.json",
            "completeness": "census_aggregate_only",
            "sha256": census_sha,
            "record_count": census_total,
        },
        {
            "snapshot_date": snapshot_date,
            "source_name": "candidate-sources.json",
            "completeness": "partial_candidate_subset",
            "sha256": cand_sha,
            "record_count": len(datasets),
        },
    ]
    return meta, datasets, dict(uncovered_counts), sources


def _load_oct_snapshot(
    catalog_path: Path,
    *,
    snapshot_date: str = DEFAULT_OCT_SNAPSHOT_DATE,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    raw_doc, sha256 = _load_json_with_sha256(catalog_path)
    if not isinstance(raw_doc, Mapping):
        raise TelemetryError("2026-10-11 taic-catalog-full.json must be a JSON object")
    payload = raw_doc.get("payload")
    if not isinstance(payload, Mapping):
        raise TelemetryError("2026-10-11 taic-catalog-full.json missing 'payload' object")
    records = payload.get("records")
    if not isinstance(records, list):
        raise TelemetryError("2026-10-11 taic-catalog-full.json missing 'payload.records' list")

    reported_total = coerce_optional_int(payload.get("total"))
    if reported_total is not None and reported_total != len(records):
        raise TelemetryError(
            f"2026-10-11 catalog count mismatch: payload.total={reported_total} "
            f"vs len(records)={len(records)}"
        )

    datasets: dict[str, dict[str, Any]] = {}
    for raw in records:
        if not isinstance(raw, Mapping):
            raise TelemetryError("2026-10-11 record entry must be an object")
        pid_raw = _normalize_optional_str(raw.get("pid"))
        if pid_raw is None:
            raise TelemetryError("2026-10-11 record entry missing 'pid'")
        pid = pid_raw.lower()
        license_id = _normalize_optional_str(raw.get("license_id"))
        if license_id is not None:
            license_id = license_id.lower()
        license_name = _normalize_optional_str(raw.get("license_name"))
        od_type = _normalize_optional_str(raw.get("od_type"))
        rights = classify_license(license_name=license_name, license_id=license_id, od_type=od_type)

        record: dict[str, Any] = {
            "pid": pid,
            "title": _normalize_text_keep_empty(raw.get("title"), redact=True),
            "description": _normalize_text_keep_empty(raw.get("description"), redact=True),
            "org_name": _normalize_text_keep_empty(raw.get("org_name"), redact=True),
            "gov_type": _normalize_optional_str(raw.get("gov_type")),
            "license_id": license_id,
            "license_name": license_name,
            "od_type": od_type,
            "license_category": rights.license_category,
            "allow_public": rights.allow_public,
            "all_size": coerce_optional_int(raw.get("all_size")),
            "official_all_token_count": None,
            "resource_count": None,
            "created": _normalize_timestamp(raw.get("created")),
            "changed": _normalize_timestamp(raw.get("changed")),
            "metadata_changed": _normalize_timestamp(raw.get("metadata_changed")),
            "detail_fetch_status": "ok",
            "has_description": True,
        }
        scan_public_record_for_pii(record)
        datasets[pid] = record

    meta: dict[str, Any] = {
        "snapshot_date": snapshot_date,
        "snapshot_at": None,
        "completeness": "full_catalog_no_resources",
    }
    source = {
        "snapshot_date": snapshot_date,
        "source_name": "taic-catalog-full.json",
        "completeness": "full_catalog_no_resources",
        "sha256": sha256,
        "record_count": len(datasets),
    }
    return meta, datasets, source


def _load_bronze_snapshot(
    bronze_dir: Path,
    *,
    snapshot_date_override: str | None = None,
    source_name: str = "bronze/catalog",
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, Any] | None,
    dict[str, Any],
]:
    state, state_sha = _load_json_with_sha256(bronze_dir / "state.json")
    datasets_raw, ds_sha = _load_json_with_sha256(bronze_dir / "datasets.json")
    resources_raw, res_sha = _load_json_with_sha256(bronze_dir / "resources.json")

    if not isinstance(state, Mapping):
        raise TelemetryError("bronze state.json must be a JSON object")
    if not isinstance(datasets_raw, list) or not isinstance(resources_raw, list):
        raise TelemetryError("bronze datasets.json and resources.json must be JSON arrays")

    snapshot_at = _normalize_timestamp(state.get("last_sync_at"))
    if snapshot_at is None:
        raise TelemetryError("bronze state.json missing valid 'last_sync_at'")
    snapshot_date = snapshot_date_override or snapshot_at[:10]

    export_count = coerce_optional_int(state.get("export_record_count"))
    if export_count is not None and export_count != len(datasets_raw):
        raise TelemetryError(
            f"bronze dataset count mismatch: state.export_record_count={export_count} "
            f"vs datasets.json={len(datasets_raw)}"
        )

    datasets: dict[str, dict[str, Any]] = {}
    for raw in datasets_raw:
        if not isinstance(raw, Mapping):
            raise TelemetryError("bronze dataset entry must be an object")
        scan_public_record_for_pii(raw)
        pid_raw = _normalize_optional_str(raw.get("pid"))
        if pid_raw is None:
            raise TelemetryError("bronze dataset entry missing 'pid'")
        pid = pid_raw.lower()
        if pid in datasets:
            raise TelemetryError(f"Duplicate dataset pid in bronze datasets.json: {pid}")
        status = _normalize_optional_str(raw.get("detail_fetch_status")) or "pending"
        lic_category = _normalize_optional_str(raw.get("license_category")) or "unknown"
        if lic_category not in VALID_LICENSE_CATEGORIES:
            raise TelemetryError(f"Unknown license_category in bronze dataset: {lic_category!r}")
        allow_public = raw.get("allow_public")
        if not isinstance(allow_public, bool):
            raise TelemetryError(f"Invalid allow_public bool in bronze dataset: {pid}")
        lic_id = _normalize_optional_str(raw.get("license_id"))
        row: dict[str, Any] = {
            "pid": pid,
            "snapshot_date": snapshot_date,
            "snapshot_at": snapshot_at,
            "title": _normalize_text_keep_empty(raw.get("title"), redact=False),
            "description": _normalize_text_keep_empty(raw.get("description"), redact=False),
            "keywords": _normalize_text_keep_empty(raw.get("keywords"), redact=False),
            "org_name": _normalize_text_keep_empty(raw.get("org_name"), redact=False),
            "gov_type": _normalize_optional_str(raw.get("gov_type")),
            "license_id": lic_id.lower() if lic_id is not None else None,
            "license_name": _normalize_optional_str(raw.get("license_name")),
            "license_effective_date": _normalize_optional_str(raw.get("license_effective_date")),
            "od_type": _normalize_optional_str(raw.get("od_type")),
            "export_license_name": _normalize_optional_str(raw.get("export_license_name")),
            "export_od_type": _normalize_optional_str(raw.get("export_od_type")),
            "license_category": lic_category,
            "allow_public": allow_public,
            "application_tag": _normalize_tag_value(raw.get("application_tag")),
            "language_tag": _normalize_tag_value(raw.get("language_tag")),
            "textual_tag": _normalize_tag_value(raw.get("textual_tag")),
            "release_year_start": _normalize_tag_value(raw.get("release_year_start")),
            "release_year_end": _normalize_tag_value(raw.get("release_year_end")),
            "coverage_temporal_start": _normalize_optional_str(raw.get("coverage_temporal_start")),
            "coverage_temporal_end": _normalize_optional_str(raw.get("coverage_temporal_end")),
            "coverage_spatial": _normalize_optional_str(raw.get("coverage_spatial")),
            "export_size_bytes": coerce_optional_int(raw.get("export_size_bytes")),
            "all_size": coerce_optional_int(raw.get("all_size")),
            "official_all_token_count": coerce_optional_int(raw.get("official_all_token_count")),
            "resource_count": coerce_optional_int(raw.get("resource_count")) or 0,
            "created": _normalize_timestamp(raw.get("created")),
            "changed": _normalize_timestamp(raw.get("changed")),
            "metadata_changed": _normalize_timestamp(raw.get("metadata_changed")),
            "export_created_at": _normalize_timestamp(raw.get("export_created_at")),
            "export_modified_at": _normalize_timestamp(raw.get("export_modified_at")),
            "detail_fetch_status": status,
            "detail_fetch_error": _normalize_optional_str(raw.get("detail_fetch_error")),
            "detail_fetched_at": _normalize_timestamp(raw.get("detail_fetched_at")),
            "data_completeness": _completeness_for_dataset(status),
            "url": _normalize_optional_str(raw.get("url")),
            "has_description": True,
        }
        datasets[pid] = row

    resources: dict[str, dict[str, Any]] = {}
    for raw in resources_raw:
        if not isinstance(raw, Mapping):
            raise TelemetryError("bronze resource entry must be an object")
        scan_public_record_for_pii(raw)
        rid = _normalize_optional_str(raw.get("rid"))
        pid_raw = _normalize_optional_str(raw.get("pid"))
        if rid is None or pid_raw is None:
            raise TelemetryError("bronze resource entry missing 'rid' or 'pid'")
        if rid in resources:
            raise TelemetryError(f"Duplicate resource rid in bronze resources.json: {rid}")
        lic_category = _normalize_optional_str(raw.get("license_category")) or "unknown"
        if lic_category not in VALID_LICENSE_CATEGORIES:
            raise TelemetryError(f"Unknown license_category in bronze resource: {lic_category!r}")
        allow_public = raw.get("allow_public")
        if not isinstance(allow_public, bool):
            raise TelemetryError(f"Invalid allow_public bool in bronze resource: {rid}")
        resource_key = _normalize_optional_str(raw.get("resource_key")) or extract_resource_key(rid)
        resources[rid] = {
            "rid": rid,
            "resource_key": resource_key,
            "pid": pid_raw.lower(),
            "snapshot_date": snapshot_date,
            "name": _normalize_text_keep_empty(raw.get("name"), redact=False),
            "description": _normalize_text_keep_empty(raw.get("description"), redact=False),
            "file_format": _normalize_optional_str(raw.get("file_format")),
            "size": coerce_optional_int(raw.get("size")),
            "hash": _normalize_hash(raw.get("hash")),
            "json_path": _normalize_optional_str(raw.get("json_path")),
            "json_size": coerce_optional_int(raw.get("json_size")),
            "official_token_count": coerce_optional_int(raw.get("official_token_count")),
            "queue_status": _normalize_optional_str(raw.get("queue_status")),
            "queue_retry_count": coerce_optional_int(raw.get("queue_retry_count")),
            "lifecycle_status": "active",
            "superseded_by_rid": None,
            "license_category": lic_category,
            "allow_public": allow_public,
            "created": _normalize_timestamp(raw.get("created")),
            "changed": _normalize_timestamp(raw.get("changed")),
            "metadata_changed": _normalize_timestamp(raw.get("metadata_changed")),
            "last_modified": _normalize_timestamp(raw.get("last_modified")),
            "url": _normalize_optional_str(raw.get("url")),
        }

    local_lag_raw = state.get("local_lag")
    local_lag: dict[str, Any] | None
    if local_lag_raw is None:
        local_lag = None
    elif isinstance(local_lag_raw, Mapping):
        scan_public_record_for_pii(local_lag_raw)
        local_lag = dict(local_lag_raw)
    else:
        raise TelemetryError("bronze state.json 'local_lag' must be an object or null")

    meta: dict[str, Any] = {
        "snapshot_date": snapshot_date,
        "snapshot_at": snapshot_at,
        "completeness": "full_catalog_with_resources",
        "export_sha256": _normalize_optional_str(state.get("export_sha256")),
    }
    source = {
        "snapshot_date": snapshot_date,
        "source_name": source_name,
        "completeness": "full_catalog_with_resources",
        "sha256": _sha256_bytes(f"{state_sha}:{ds_sha}:{res_sha}".encode("ascii")),
        "export_sha256": _normalize_optional_str(state.get("export_sha256")),
        "record_count": len(datasets),
        "resource_count": len(resources),
    }
    return meta, datasets, resources, local_lag, source


def _build_dataset_changes(
    *,
    prev_meta: Mapping[str, Any],
    curr_meta: Mapping[str, Any],
    prev_datasets: Mapping[str, Mapping[str, Any]],
    curr_datasets: Mapping[str, Mapping[str, Any]],
    comparability: str,
    uncovered_license_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    snap_from = str(prev_meta["snapshot_date"])
    snap_to = str(curr_meta["snapshot_date"])
    from_at = prev_meta.get("snapshot_at")
    to_at = curr_meta.get("snapshot_at")
    from_comp = str(prev_meta["completeness"])
    to_comp = str(curr_meta["completeness"])
    uncovered = uncovered_license_ids or set()

    events: list[dict[str, Any]] = []

    def _base(pid: str, event_type: str) -> dict[str, Any]:
        return {
            "change_id": _make_change_id(snap_from, snap_to, "dataset", pid, event_type),
            "snapshot_from": snap_from,
            "snapshot_to": snap_to,
            "snapshot_from_at": from_at,
            "snapshot_to_at": to_at,
            "snapshot_from_completeness": from_comp,
            "snapshot_to_completeness": to_comp,
            "comparability": comparability,
            "entity_type": "dataset",
            "entity_id": pid,
            "pid": pid,
            "rid": None,
            "resource_key": None,
            "event_type": event_type,
            "changed_fields": None,
            "before_license_category": None,
            "after_license_category": None,
            "before_allow_public": None,
            "after_allow_public": None,
            "before_od_type": None,
            "after_od_type": None,
            "before_all_size": None,
            "after_all_size": None,
            "before_official_token_count": None,
            "after_official_token_count": None,
            "before_hash": None,
            "after_hash": None,
            "superseded_by_rid": None,
            "org_name": None,
        }

    prev_pids = set(prev_datasets)
    curr_pids = set(curr_datasets)

    for pid in sorted(curr_pids - prev_pids):
        curr = curr_datasets[pid]
        lic_id = curr.get("license_id")
        if isinstance(lic_id, str) and lic_id.lower() in uncovered:
            continue
        row = _base(pid, "dataset_added")
        row["after_license_category"] = curr.get("license_category")
        row["after_allow_public"] = curr.get("allow_public")
        row["after_od_type"] = curr.get("od_type")
        row["after_all_size"] = curr.get("all_size")
        row["after_official_token_count"] = curr.get("official_all_token_count")
        row["org_name"] = curr.get("org_name")
        events.append(row)

    for pid in sorted(prev_pids - curr_pids):
        prev = prev_datasets[pid]
        row = _base(pid, "dataset_removed")
        row["before_license_category"] = prev.get("license_category")
        row["before_allow_public"] = prev.get("allow_public")
        row["before_od_type"] = prev.get("od_type")
        row["before_all_size"] = prev.get("all_size")
        row["before_official_token_count"] = prev.get("official_all_token_count")
        row["org_name"] = prev.get("org_name")
        events.append(row)

    for pid in sorted(prev_pids & curr_pids):
        prev = prev_datasets[pid]
        curr = curr_datasets[pid]
        both_detail_ok = (
            prev.get("detail_fetch_status") == "ok" and curr.get("detail_fetch_status") == "ok"
        )
        lic_fields = (
            ("license_category", "allow_public", "od_type", "license_id")
            if both_detail_ok
            else ("license_category", "allow_public")
        )
        changed_lic = sorted(f for f in lic_fields if prev.get(f) != curr.get(f))
        if changed_lic:
            row = _base(pid, "dataset_license_changed")
            row["changed_fields"] = ",".join(changed_lic)
            row["before_license_category"] = prev.get("license_category")
            row["after_license_category"] = curr.get("license_category")
            row["before_allow_public"] = prev.get("allow_public")
            row["after_allow_public"] = curr.get("allow_public")
            row["before_od_type"] = prev.get("od_type")
            row["after_od_type"] = curr.get("od_type")
            row["org_name"] = curr.get("org_name")
            events.append(row)

        meta_fields = ["title", "org_name", "all_size", "changed", "metadata_changed"]
        if prev.get("has_description") and curr.get("has_description"):
            meta_fields.append("description")
        changed_meta = sorted(f for f in meta_fields if prev.get(f) != curr.get(f))
        if changed_meta:
            row = _base(pid, "dataset_metadata_updated")
            row["changed_fields"] = ",".join(changed_meta)
            row["before_all_size"] = prev.get("all_size")
            row["after_all_size"] = curr.get("all_size")
            row["before_official_token_count"] = prev.get("official_all_token_count")
            row["after_official_token_count"] = curr.get("official_all_token_count")
            row["org_name"] = curr.get("org_name")
            events.append(row)

    return events


def _build_resource_changes(
    *,
    prev_meta: Mapping[str, Any],
    curr_meta: Mapping[str, Any],
    prev_resources: Mapping[str, Mapping[str, Any]],
    curr_resources: Mapping[str, Mapping[str, Any]],
    curr_datasets: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    snap_from = str(prev_meta["snapshot_date"])
    snap_to = str(curr_meta["snapshot_date"])
    from_at = prev_meta.get("snapshot_at")
    to_at = curr_meta.get("snapshot_at")
    from_comp = str(prev_meta["completeness"])
    to_comp = str(curr_meta["completeness"])

    prev_rids = set(prev_resources)
    curr_rids = set(curr_resources)
    added_rids = sorted(curr_rids - prev_rids)
    removed_rids = sorted(prev_rids - curr_rids)

    added_by_hash: dict[str, list[Mapping[str, Any]]] = {}
    for rid in added_rids:
        row = curr_resources[rid]
        digest = _normalize_hash(row.get("hash"))
        if digest is not None:
            added_by_hash.setdefault(digest, []).append(row)

    events: list[dict[str, Any]] = []
    historical_rows: dict[str, dict[str, Any]] = {}

    def _base(rid: str, pid: str, resource_key: str | None, event_type: str) -> dict[str, Any]:
        org_name = curr_datasets.get(pid, {}).get("org_name")
        return {
            "change_id": _make_change_id(snap_from, snap_to, "resource", rid, event_type),
            "snapshot_from": snap_from,
            "snapshot_to": snap_to,
            "snapshot_from_at": from_at,
            "snapshot_to_at": to_at,
            "snapshot_from_completeness": from_comp,
            "snapshot_to_completeness": to_comp,
            "comparability": "full_dataset_and_resource_catalog",
            "entity_type": "resource",
            "entity_id": rid,
            "pid": pid,
            "rid": rid,
            "resource_key": resource_key,
            "event_type": event_type,
            "changed_fields": None,
            "before_license_category": None,
            "after_license_category": None,
            "before_allow_public": None,
            "after_allow_public": None,
            "before_od_type": None,
            "after_od_type": None,
            "before_all_size": None,
            "after_all_size": None,
            "before_official_token_count": None,
            "after_official_token_count": None,
            "before_hash": None,
            "after_hash": None,
            "superseded_by_rid": None,
            "org_name": org_name,
        }

    for rid in added_rids:
        curr = curr_resources[rid]
        row = _base(rid, str(curr["pid"]), curr.get("resource_key"), "resource_added")
        row["after_license_category"] = curr.get("license_category")
        row["after_allow_public"] = curr.get("allow_public")
        row["after_all_size"] = curr.get("size")
        row["after_official_token_count"] = curr.get("official_token_count")
        row["after_hash"] = _normalize_hash(curr.get("hash"))
        events.append(row)

    for old_rid in removed_rids:
        old = prev_resources[old_rid]
        old_pid = str(old["pid"])
        old_hash = _normalize_hash(old.get("hash"))
        old_key = old.get("resource_key") or extract_resource_key(old_rid)
        replacement: Mapping[str, Any] | None = None
        if old_hash is not None:
            candidates = added_by_hash.get(old_hash, [])
            if candidates:
                same_pid = [c for c in candidates if str(c["pid"]) == old_pid]
                replacement = same_pid[0] if same_pid else candidates[0]

        if replacement is not None:
            new_rid = str(replacement["rid"])
            event = _base(old_rid, old_pid, old_key, "resource_superseded")
            event["before_license_category"] = old.get("license_category")
            event["before_allow_public"] = old.get("allow_public")
            event["before_all_size"] = old.get("size")
            event["before_official_token_count"] = old.get("official_token_count")
            event["before_hash"] = old_hash
            event["after_hash"] = _normalize_hash(replacement.get("hash"))
            event["superseded_by_rid"] = new_rid
            events.append(event)
            historical_rows[old_rid] = {
                **dict(old),
                "lifecycle_status": "superseded",
                "superseded_by_rid": new_rid,
            }
        else:
            event = _base(old_rid, old_pid, old_key, "resource_removed")
            event["before_license_category"] = old.get("license_category")
            event["before_allow_public"] = old.get("allow_public")
            event["before_all_size"] = old.get("size")
            event["before_official_token_count"] = old.get("official_token_count")
            event["before_hash"] = old_hash
            events.append(event)
            historical_rows[old_rid] = {
                **dict(old),
                "lifecycle_status": "removed",
                "superseded_by_rid": None,
            }

    for rid in sorted(prev_rids & curr_rids):
        prev = prev_resources[rid]
        curr = curr_resources[rid]
        changed = sorted(f for f in _RESOURCE_CONTENT_FIELDS if prev.get(f) != curr.get(f))
        if changed:
            event = _base(
                rid, str(curr["pid"]), curr.get("resource_key"), "resource_content_changed"
            )
            event["changed_fields"] = ",".join(changed)
            event["before_all_size"] = prev.get("size")
            event["after_all_size"] = curr.get("size")
            event["before_official_token_count"] = prev.get("official_token_count")
            event["after_official_token_count"] = curr.get("official_token_count")
            event["before_hash"] = _normalize_hash(prev.get("hash"))
            event["after_hash"] = _normalize_hash(curr.get("hash"))
            events.append(event)

    return events, historical_rows


def _rows_to_table(rows: Sequence[Mapping[str, Any]], schema: pa.Schema) -> pa.Table:
    columns: dict[str, pa.Array[Any]] = {}
    for field in schema:
        values = [row.get(field.name) for row in rows]
        columns[field.name] = pa.array(values, type=field.type)
    return pa.table(columns, schema=schema)


def _is_forbidden_column(name: str) -> bool:
    lowered = name.strip().lower()
    return lowered in _FORBIDDEN_KEY_EXACT or lowered.startswith(_FORBIDDEN_KEY_PREFIXES)


def _scan_table_for_pii(table: pa.Table, table_name: str) -> None:
    for col_name in table.column_names:
        if _is_forbidden_column(col_name):
            raise PiiLeakError([f"$.{table_name}.<column:{col_name}>:forbidden_key"])
    for row in table.to_pylist():
        scan_public_record_for_pii(row)


def _compute_time_series(
    *,
    as_of: str,
    last_sync_at: str,
    datasets_rows: Sequence[Mapping[str, Any]],
    resources_rows: Sequence[Mapping[str, Any]],
    changes_rows: Sequence[Mapping[str, Any]],
    historical_context: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    active_resources = [r for r in resources_rows if r.get("lifecycle_status") == "active"]
    curr_license_counts: Counter[str] = Counter(str(r["license_category"]) for r in datasets_rows)
    curr_allow_public = sum(1 for r in datasets_rows if r.get("allow_public") is True)
    curr_all_size = sum(int(r["all_size"]) for r in datasets_rows if r.get("all_size") is not None)
    curr_tokens = sum(
        int(r["official_all_token_count"])
        for r in datasets_rows
        if r.get("official_all_token_count") is not None
    )
    curr_detail_ok = sum(1 for r in datasets_rows if r.get("detail_fetch_status") == "ok")
    curr_detail_error = sum(1 for r in datasets_rows if r.get("detail_fetch_status") == "error")

    latest_point: dict[str, Any] = {
        "snapshot_date": as_of,
        "snapshot_at": last_sync_at,
        "completeness": "full_catalog_with_resources",
        "datasets_total": len(datasets_rows),
        "datasets_candidate_subset": None,
        "datasets_detail_ok": curr_detail_ok,
        "datasets_detail_error": curr_detail_error,
        "allow_public_datasets": curr_allow_public,
        "official_all_token_count": curr_tokens,
        "candidate_subset_official_all_token_count": None,
        "candidate_subset_resource_count": None,
        "all_size_bytes": curr_all_size,
        "resources_total": len(active_resources),
        "license_counts": dict(sorted(curr_license_counts.items())),
    }

    transitions: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in changes_rows:
        key = (str(row["snapshot_from"]), str(row["snapshot_to"]))
        transitions.setdefault(key, []).append(row)

    # Walk backwards along the chain of snapshot transitions ending at `as_of`.
    incoming_by_to: dict[str, list[tuple[str, str]]] = {}
    for snap_from, snap_to in sorted(transitions):
        incoming_by_to.setdefault(snap_to, []).append((snap_from, snap_to))

    census_overlay: Mapping[str, Any] | None = None
    if historical_context is not None and isinstance(
        historical_context.get("census_overlay"), Mapping
    ):
        census_overlay = historical_context["census_overlay"]

    running_total = len(datasets_rows)
    running_allow_public = curr_allow_public
    running_license_counts = Counter(curr_license_counts)
    running_all_size = curr_all_size
    running_resources: int | None = len(active_resources)

    points_rev: list[dict[str, Any]] = [latest_point]
    curr_date = as_of
    visited: set[str] = {as_of}

    while curr_date in incoming_by_to:
        # Pick the most recent transition ending at curr_date.
        snap_from, snap_to = sorted(incoming_by_to[curr_date])[-1]
        if snap_from in visited:
            break
        visited.add(snap_from)
        tx_rows = transitions[(snap_from, snap_to)]
        first = tx_rows[0]
        from_at = first.get("snapshot_from_at")
        from_comp = str(first["snapshot_from_completeness"])
        comparability = str(first["comparability"])

        # Step dataset counts, licenses, allow_public, and all_size backwards.
        covered_added = 0
        covered_removed = 0
        delta_all_size = 0
        resource_events_present = False
        res_added = 0
        res_removed = 0

        for ev in tx_rows:
            etype = str(ev["event_type"])
            if etype == "dataset_added":
                running_total -= 1
                covered_added += 1
                after_cat = ev.get("after_license_category")
                if isinstance(after_cat, str):
                    running_license_counts[after_cat] -= 1
                    if running_license_counts[after_cat] == 0:
                        del running_license_counts[after_cat]
                if ev.get("after_allow_public") is True:
                    running_allow_public -= 1
                if ev.get("after_all_size") is not None:
                    delta_all_size -= int(ev["after_all_size"])
            elif etype == "dataset_removed":
                running_total += 1
                covered_removed += 1
                before_cat = ev.get("before_license_category")
                if isinstance(before_cat, str):
                    running_license_counts[before_cat] += 1
                if ev.get("before_allow_public") is True:
                    running_allow_public += 1
                if ev.get("before_all_size") is not None:
                    delta_all_size += int(ev["before_all_size"])
            elif etype == "dataset_license_changed":
                before_cat = ev.get("before_license_category")
                after_cat = ev.get("after_license_category")
                if before_cat != after_cat:
                    if isinstance(after_cat, str):
                        running_license_counts[after_cat] -= 1
                        if running_license_counts[after_cat] == 0:
                            del running_license_counts[after_cat]
                    if isinstance(before_cat, str):
                        running_license_counts[before_cat] += 1
                before_pub = ev.get("before_allow_public")
                after_pub = ev.get("after_allow_public")
                if before_pub != after_pub:
                    if after_pub is True:
                        running_allow_public -= 1
                    if before_pub is True:
                        running_allow_public += 1
            elif etype == "dataset_metadata_updated":
                before_sz = ev.get("before_all_size")
                after_sz = ev.get("after_all_size")
                if before_sz != after_sz:
                    delta_all_size += (int(before_sz) if before_sz is not None else 0) - (
                        int(after_sz) if after_sz is not None else 0
                    )
            elif etype == "resource_added":
                resource_events_present = True
                res_added += 1
            elif etype in {"resource_removed", "resource_superseded"}:
                resource_events_present = True
                res_removed += 1

        running_all_size += delta_all_size
        if comparability == "full_dataset_and_resource_catalog" and running_resources is not None:
            running_resources = running_resources - res_added + res_removed
        elif not resource_events_present:
            running_resources = None

        if from_comp == "partial_candidate_subset":
            overlay_matches = (
                census_overlay is not None and census_overlay.get("snapshot_date") == snap_from
            )
            if overlay_matches and census_overlay is not None:
                uncovered_map = census_overlay.get("uncovered_license_counts")
                if not isinstance(uncovered_map, Mapping):
                    raise TelemetryValidationError(
                        "historical_context.census_overlay missing uncovered_license_counts"
                    )
                uncovered_cats = {str(k): int(v) for k, v in uncovered_map.items()}
                covered_counts = {
                    cat: cnt
                    for cat, cnt in running_license_counts.items()
                    if cat not in uncovered_cats
                }
                candidate_subset_total = sum(covered_counts.values())
                merged_counts = {**covered_counts, **uncovered_cats}
                datasets_total = sum(merged_counts.values())
                all_size_bytes: int | None = coerce_optional_int(
                    census_overlay.get("all_size_bytes")
                )
                cand_tokens = coerce_optional_int(
                    census_overlay.get("candidate_subset_official_all_token_count")
                )
                cand_resources = coerce_optional_int(
                    census_overlay.get("candidate_subset_resource_count")
                )
                reported_total = coerce_optional_int(census_overlay.get("datasets_total"))
                if reported_total is not None and reported_total != datasets_total:
                    raise TelemetryValidationError(
                        f"Census overlay mismatch for {snap_from}: "
                        f"expected {reported_total}, reconstructed {datasets_total}"
                    )
                completeness_label = "census_aggregate_plus_partial_candidates"
            else:
                candidate_subset_total = running_total
                merged_counts = dict(sorted(running_license_counts.items()))
                datasets_total = running_total
                all_size_bytes = running_all_size
                cand_tokens = None
                cand_resources = None
                completeness_label = from_comp

            points_rev.append(
                {
                    "snapshot_date": snap_from,
                    "snapshot_at": from_at,
                    "completeness": completeness_label,
                    "datasets_total": datasets_total,
                    "datasets_candidate_subset": candidate_subset_total,
                    "datasets_detail_ok": None,
                    "datasets_detail_error": None,
                    "allow_public_datasets": running_allow_public,
                    "official_all_token_count": None,
                    "candidate_subset_official_all_token_count": cand_tokens,
                    "candidate_subset_resource_count": cand_resources,
                    "all_size_bytes": all_size_bytes,
                    "resources_total": None,
                    "license_counts": dict(sorted(merged_counts.items())),
                }
            )
            running_total = datasets_total
            running_license_counts = Counter(merged_counts)
            if all_size_bytes is not None:
                running_all_size = all_size_bytes
        else:
            points_rev.append(
                {
                    "snapshot_date": snap_from,
                    "snapshot_at": from_at,
                    "completeness": from_comp,
                    "datasets_total": running_total,
                    "datasets_candidate_subset": None,
                    "datasets_detail_ok": None,
                    "datasets_detail_error": None,
                    "allow_public_datasets": running_allow_public,
                    "official_all_token_count": None,
                    "candidate_subset_official_all_token_count": None,
                    "candidate_subset_resource_count": None,
                    "all_size_bytes": running_all_size,
                    "resources_total": running_resources,
                    "license_counts": dict(sorted(running_license_counts.items())),
                }
            )

        curr_date = snap_from

    points_rev.reverse()
    return points_rev


def project_telemetry_from_tables(
    *,
    datasets_table: pa.Table,
    resources_table: pa.Table,
    changes_table: pa.Table,
    artifacts: Mapping[str, Mapping[str, Any]],
    provenance: Mapping[str, Any],
    historical_context: Mapping[str, Any] | None,
    local_lag: Mapping[str, Any] | None,
    limitations: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Deterministically project ``telemetry.json`` from the 3 public Parquet tables."""
    ds_rows = datasets_table.to_pylist()
    res_rows = resources_table.to_pylist()
    chg_rows = changes_table.to_pylist()

    if not ds_rows:
        raise TelemetryValidationError("datasets.parquet cannot be empty")

    as_of = max(str(r["snapshot_date"]) for r in ds_rows)
    last_sync_at = max(str(r["snapshot_at"]) for r in ds_rows)

    active_res = [r for r in res_rows if r.get("lifecycle_status") == "active"]
    superseded_res = [r for r in res_rows if r.get("lifecycle_status") == "superseded"]
    removed_res = [r for r in res_rows if r.get("lifecycle_status") == "removed"]

    ds_total = len(ds_rows)
    ds_ok = sum(1 for r in ds_rows if r.get("detail_fetch_status") == "ok")
    ds_err = sum(1 for r in ds_rows if r.get("detail_fetch_status") == "error")
    ds_pending = sum(1 for r in ds_rows if r.get("detail_fetch_status") == "pending")
    ds_with_tok = sum(1 for r in ds_rows if r.get("official_all_token_count") is not None)
    ds_tok_sum = sum(
        int(r["official_all_token_count"])
        for r in ds_rows
        if r.get("official_all_token_count") is not None
    )
    ds_all_size_sum = sum(int(r["all_size"]) for r in ds_rows if r.get("all_size") is not None)
    ds_export_size_sum = sum(
        int(r["export_size_bytes"]) for r in ds_rows if r.get("export_size_bytes") is not None
    )

    res_active_total = len(active_res)
    res_with_tok = sum(1 for r in active_res if r.get("official_token_count") is not None)
    res_missing_tok = res_active_total - res_with_tok
    res_missing_json_path = sum(1 for r in active_res if not r.get("json_path"))
    res_tok_sum = sum(
        int(r["official_token_count"])
        for r in active_res
        if r.get("official_token_count") is not None
    )
    res_size_sum = sum(int(r["size"]) for r in active_res if r.get("size") is not None)
    res_json_size_sum = sum(
        int(r["json_size"]) for r in active_res if r.get("json_size") is not None
    )

    distinct_orgs = len({str(r["org_name"]) for r in ds_rows if r.get("org_name")})

    denominators: dict[str, Any] = {
        "datasets_total": ds_total,
        "datasets_detail_ok": ds_ok,
        "datasets_detail_error": ds_err,
        "datasets_detail_pending": ds_pending,
        "datasets_with_official_tokens": ds_with_tok,
        "resources_total": len(res_rows),
        "resources_active": res_active_total,
        "resources_superseded": len(superseded_res),
        "resources_removed": len(removed_res),
        "resources_with_official_tokens": res_with_tok,
        "resources_missing_official_tokens": res_missing_tok,
        "resources_missing_json_path": res_missing_json_path,
        "organizations_distinct": distinct_orgs,
        "official_all_token_count_sum": ds_tok_sum,
        "official_resource_token_count_sum": res_tok_sum,
        "token_sum_reconciled": ds_tok_sum == res_tok_sum,
        "all_size_bytes_sum": ds_all_size_sum,
        "export_size_bytes_sum": ds_export_size_sum,
        "resource_size_bytes_sum": res_size_sum,
        "resource_json_size_bytes_sum": res_json_size_sum,
    }

    # Rights distribution by (license_category, allow_public) and by allow_public.
    rights_ds: Counter[tuple[str, bool]] = Counter()
    rights_tok: Counter[tuple[str, bool]] = Counter()
    rights_size: Counter[tuple[str, bool]] = Counter()
    rights_res: Counter[tuple[str, bool]] = Counter()
    for row in ds_rows:
        key = (str(row["license_category"]), bool(row["allow_public"]))
        rights_ds[key] += 1
        rights_tok[key] += int(row["official_all_token_count"] or 0)
        rights_size[key] += int(row["all_size"] or 0)
    for row in active_res:
        key = (str(row["license_category"]), bool(row["allow_public"]))
        rights_res[key] += 1

    rights_keys = sorted(
        rights_ds.keys() | rights_res.keys(),
        key=lambda k: (-rights_tok[k], -rights_ds[k], k[0], not k[1]),
    )
    by_category = [
        {
            "license_category": cat,
            "allow_public": pub,
            "datasets": rights_ds[(cat, pub)],
            "dataset_share": _share(rights_ds[(cat, pub)], ds_total),
            "resources": rights_res[(cat, pub)],
            "resource_share": _share(rights_res[(cat, pub)], res_active_total),
            "official_token_count": rights_tok[(cat, pub)],
            "official_token_share": _share(rights_tok[(cat, pub)], ds_tok_sum),
            "all_size_bytes": rights_size[(cat, pub)],
        }
        for cat, pub in rights_keys
    ]

    by_allow_public: dict[str, dict[str, Any]] = {}
    for flag in (True, False):
        f_ds = sum(cnt for (_, pub), cnt in rights_ds.items() if pub is flag)
        f_res = sum(cnt for (_, pub), cnt in rights_res.items() if pub is flag)
        f_tok = sum(cnt for (_, pub), cnt in rights_tok.items() if pub is flag)
        by_allow_public["true" if flag else "false"] = {
            "datasets": f_ds,
            "dataset_share": _share(f_ds, ds_total),
            "resources": f_res,
            "resource_share": _share(f_res, res_active_total),
            "official_token_count": f_tok,
            "official_token_share": _share(f_tok, ds_tok_sum),
        }

    # Gov type distribution.
    gov_ds: Counter[str | None] = Counter()
    gov_tok: Counter[str | None] = Counter()
    for row in ds_rows:
        gt = str(row["gov_type"]) if row.get("gov_type") is not None else None
        gov_ds[gt] += 1
        gov_tok[gt] += int(row["official_all_token_count"] or 0)
    gov_type_distribution = [
        {
            "gov_type": gt,
            "datasets": gov_ds[gt],
            "dataset_share": _share(gov_ds[gt], ds_total),
            "official_token_count": gov_tok[gt],
            "official_token_share": _share(gov_tok[gt], ds_tok_sum),
        }
        for gt in sorted(gov_ds, key=lambda g: (g is None, -gov_tok[g], -gov_ds[g], g or ""))
    ]

    # File format distribution (active resources).
    fmt_res: Counter[str | None] = Counter()
    fmt_tok: Counter[str | None] = Counter()
    fmt_size: Counter[str | None] = Counter()
    for row in active_res:
        fmt = str(row["file_format"]) if row.get("file_format") is not None else None
        fmt_res[fmt] += 1
        fmt_tok[fmt] += int(row["official_token_count"] or 0)
        fmt_size[fmt] += int(row["size"] or 0)
    file_format_distribution = [
        {
            "file_format": fmt,
            "resources": fmt_res[fmt],
            "resource_share": _share(fmt_res[fmt], res_active_total),
            "official_token_count": fmt_tok[fmt],
            "official_token_share": _share(fmt_tok[fmt], res_tok_sum),
            "size_bytes": fmt_size[fmt],
        }
        for fmt in sorted(fmt_res, key=lambda f: (f is None, -fmt_tok[f], -fmt_res[f], f or ""))
    ]

    # Queue status distribution (active resources).
    q_counts: Counter[str | None] = Counter()
    for row in active_res:
        qs = str(row["queue_status"]) if row.get("queue_status") is not None else None
        q_counts[qs] += 1
    queue_status_distribution = [
        {
            "queue_status": qs,
            "resources": q_counts[qs],
            "resource_share": _share(q_counts[qs], res_active_total),
        }
        for qs in sorted(q_counts, key=lambda q: (q is None, -q_counts[q], q or ""))
    ]

    # Organization breakdown and concentration metrics.
    org_ds: Counter[str] = Counter()
    org_tok: Counter[str] = Counter()
    org_size: Counter[str] = Counter()
    org_pub_ds: Counter[str] = Counter()
    org_pub_tok: Counter[str] = Counter()
    for row in ds_rows:
        org = str(row["org_name"]) if row.get("org_name") else "(unknown)"
        org_ds[org] += 1
        tok = int(row["official_all_token_count"] or 0)
        org_tok[org] += tok
        org_size[org] += int(row["all_size"] or 0)
        if row.get("allow_public") is True:
            org_pub_ds[org] += 1
            org_pub_tok[org] += tok

    sorted_orgs = sorted(org_ds, key=lambda o: (-org_tok[o], -org_ds[o], o))
    top_names = sorted_orgs[:MAX_TOP_ORGANIZATIONS]
    other_names = sorted_orgs[MAX_TOP_ORGANIZATIONS:]

    top_organizations = [
        {
            "org_name": org,
            "datasets": org_ds[org],
            "dataset_share": _share(org_ds[org], ds_total),
            "official_token_count": org_tok[org],
            "official_token_share": _share(org_tok[org], ds_tok_sum),
            "ogdl_public_datasets": org_pub_ds[org],
            "ogdl_public_tokens": org_pub_tok[org],
            "all_size_bytes": org_size[org],
        }
        for org in top_names
    ]

    others: dict[str, Any] | None = None
    if other_names:
        o_ds = sum(org_ds[o] for o in other_names)
        o_tok = sum(org_tok[o] for o in other_names)
        o_pub_ds = sum(org_pub_ds[o] for o in other_names)
        o_pub_tok = sum(org_pub_tok[o] for o in other_names)
        o_size = sum(org_size[o] for o in other_names)
        others = {
            "organization_count": len(other_names),
            "datasets": o_ds,
            "dataset_share": _share(o_ds, ds_total),
            "official_token_count": o_tok,
            "official_token_share": _share(o_tok, ds_tok_sum),
            "ogdl_public_datasets": o_pub_ds,
            "ogdl_public_tokens": o_pub_tok,
            "all_size_bytes": o_size,
        }

    hhi = (
        round(sum((org_tok[o] / ds_tok_sum) ** 2 for o in sorted_orgs), 6)
        if ds_tok_sum > 0
        else None
    )
    concentration = {
        "top_1_token_share": _share(sum(org_tok[o] for o in sorted_orgs[:1]), ds_tok_sum),
        "top_5_token_share": _share(sum(org_tok[o] for o in sorted_orgs[:5]), ds_tok_sum),
        "top_10_token_share": _share(sum(org_tok[o] for o in sorted_orgs[:10]), ds_tok_sum),
        "top_20_token_share": _share(sum(org_tok[o] for o in sorted_orgs[:20]), ds_tok_sum),
        "hhi_official_tokens": hhi,
    }

    # Changes summary grouped by (snapshot_from, snapshot_to).
    tx_groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in chg_rows:
        tx_key = (str(row["snapshot_from"]), str(row["snapshot_to"]))
        tx_groups.setdefault(tx_key, []).append(row)

    changes_summary: list[dict[str, Any]] = []
    for snap_from, snap_to in sorted(tx_groups):
        group = tx_groups[(snap_from, snap_to)]
        first = group[0]
        event_counts = Counter(str(r["event_type"]) for r in group)
        changes_summary.append(
            {
                "snapshot_from": snap_from,
                "snapshot_to": snap_to,
                "comparability": str(first["comparability"]),
                "snapshot_from_completeness": str(first["snapshot_from_completeness"]),
                "snapshot_to_completeness": str(first["snapshot_to_completeness"]),
                "counts": {et: event_counts.get(et, 0) for et in _CHANGE_EVENT_TYPES},
            }
        )

    time_series = _compute_time_series(
        as_of=as_of,
        last_sync_at=last_sync_at,
        datasets_rows=ds_rows,
        resources_rows=res_rows,
        changes_rows=chg_rows,
        historical_context=historical_context,
    )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "as_of": as_of,
        "last_sync_at": last_sync_at,
        "provenance": dict(provenance),
        "historical_context": dict(historical_context) if historical_context is not None else None,
        "artifacts": {name: dict(artifacts[name]) for name in PARQUET_FILES},
        "denominators": denominators,
        "rights_distribution": {
            "by_category": by_category,
            "by_allow_public": by_allow_public,
            "unknown_datasets": sum(1 for r in ds_rows if r.get("license_category") == "unknown"),
        },
        "gov_type_distribution": gov_type_distribution,
        "file_format_distribution": file_format_distribution,
        "queue_status_distribution": queue_status_distribution,
        "organizations": {
            "total_organizations": len(sorted_orgs),
            "concentration": concentration,
            "top_organizations": top_organizations,
            "others": others,
        },
        "time_series": time_series,
        "changes_summary": changes_summary,
        "local_lag": dict(local_lag) if local_lag is not None else None,
        "limitations": list(limitations) if limitations is not None else list(_DEFAULT_LIMITATIONS),
    }
    return payload


def _serialize_telemetry(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n").encode(
        "utf-8"
    )


def validate_telemetry_bundle(
    telemetry_dir: Path,
    *,
    expected_telemetry_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of the 3 Parquet tables and ``telemetry.json``.

    Checks:
    - Exact 4 expected files exist (no ``sync_status.json``, ``batches/``, etc.).
    - ``telemetry.json`` size is strictly below ``MAX_TELEMETRY_BYTES`` (200 KB).
    - Optional pinned ``expected_telemetry_sha256`` matches.
    - All 3 Parquet files match recorded SHA-256, byte size, and row counts.
    - Exact Parquet schemas with zero forbidden PII column names.
    - Primary key uniqueness (``pid``, ``rid``, ``change_id``) and ``resource_key == rid[6:]``.
    - Full fail-closed ``scan_public_record_for_pii()`` across ``telemetry.json`` and all rows.
    - 100% deterministic equality between ``telemetry.json`` and re-projection from the 3 tables.
    """
    if not telemetry_dir.exists() or not telemetry_dir.is_dir():
        raise TelemetryValidationError(f"Telemetry directory does not exist: {telemetry_dir}")

    actual_entries = {p.name for p in telemetry_dir.iterdir()}
    unexpected = sorted(actual_entries - EXPECTED_BUNDLE_FILES)
    missing = sorted(EXPECTED_BUNDLE_FILES - actual_entries)
    if unexpected:
        raise TelemetryValidationError(f"Unexpected artifacts in telemetry directory: {unexpected}")
    if missing:
        raise TelemetryValidationError(
            f"Missing required artifacts in telemetry directory: {missing}"
        )

    tel_path = telemetry_dir / TELEMETRY_FILE
    tel_bytes = tel_path.read_bytes()
    if len(tel_bytes) >= MAX_TELEMETRY_BYTES:
        raise TelemetryValidationError(
            f"{TELEMETRY_FILE} size {len(tel_bytes)} bytes exceeds limit (< {MAX_TELEMETRY_BYTES})"
        )

    tel_sha256 = _sha256_bytes(tel_bytes)
    if (
        expected_telemetry_sha256 is not None
        and tel_sha256 != expected_telemetry_sha256.strip().lower()
    ):
        raise TelemetryValidationError(
            f"{TELEMETRY_FILE} SHA-256 mismatch: expected {expected_telemetry_sha256}, "
            f"got {tel_sha256}"
        )

    try:
        tel = json.loads(tel_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TelemetryValidationError(f"{TELEMETRY_FILE} is not valid UTF-8 JSON") from exc
    if not isinstance(tel, Mapping):
        raise TelemetryValidationError(f"{TELEMETRY_FILE} must be a JSON object")

    scan_public_record_for_pii(tel)

    artifacts = tel.get("artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(PARQUET_FILES):
        raise TelemetryValidationError(f"{TELEMETRY_FILE} 'artifacts' must match {PARQUET_FILES}")

    tables: dict[str, pa.Table] = {}
    verified_artifacts: dict[str, dict[str, Any]] = {}
    for filename in PARQUET_FILES:
        file_path = telemetry_dir / filename
        meta = artifacts[filename]
        if not isinstance(meta, Mapping):
            raise TelemetryValidationError(f"Invalid artifact metadata for {filename}")

        actual_size = file_path.stat().st_size
        actual_sha = _sha256_file(file_path)
        table = pq.read_table(file_path)

        expected_schema = _TABLE_SCHEMAS[filename]
        for col_name in table.column_names:
            if _is_forbidden_column(col_name):
                raise PiiLeakError([f"$.{filename}.<column:{col_name}>:forbidden_key"])
        if table.schema != expected_schema:
            raise TelemetryValidationError(f"Schema mismatch in {filename}")

        if meta.get("sha256") != actual_sha:
            raise TelemetryValidationError(
                f"{filename} SHA-256 mismatch: expected {meta.get('sha256')}, got {actual_sha}"
            )
        if meta.get("size_bytes") != actual_size:
            raise TelemetryValidationError(
                f"{filename} size mismatch: expected {meta.get('size_bytes')}, got {actual_size}"
            )
        if meta.get("row_count") != table.num_rows:
            raise TelemetryValidationError(
                f"{filename} row_count mismatch: expected {meta.get('row_count')}, "
                f"got {table.num_rows}"
            )

        _scan_table_for_pii(table, filename)
        tables[filename] = table
        verified_artifacts[filename] = {
            "row_count": table.num_rows,
            "size_bytes": actual_size,
            "sha256": actual_sha,
        }

    # Primary key uniqueness and invariant checks.
    ds_rows = tables[DATASETS_FILE].to_pylist()
    res_rows = tables[RESOURCES_FILE].to_pylist()
    chg_rows = tables[CHANGES_FILE].to_pylist()

    if len({r["pid"] for r in ds_rows}) != len(ds_rows):
        raise TelemetryValidationError("Duplicate pid detected in datasets.parquet")
    if len({r["rid"] for r in res_rows}) != len(res_rows):
        raise TelemetryValidationError("Duplicate rid detected in resources.parquet")
    if len({r["change_id"] for r in chg_rows}) != len(chg_rows):
        raise TelemetryValidationError("Duplicate change_id detected in changes.parquet")

    for row in ds_rows:
        if row["license_category"] not in VALID_LICENSE_CATEGORIES:
            raise TelemetryValidationError(
                f"Invalid license_category in datasets.parquet: {row['license_category']!r}"
            )
    for row in res_rows:
        if row["license_category"] not in VALID_LICENSE_CATEGORIES:
            raise TelemetryValidationError(
                f"Invalid license_category in resources.parquet: {row['license_category']!r}"
            )
        rid = str(row["rid"])
        expected_key = extract_resource_key(rid)
        if row["resource_key"] != expected_key:
            raise TelemetryValidationError(
                f"resource_key mismatch in resources.parquet for rid={rid}"
            )
        if row["lifecycle_status"] not in {"active", "superseded", "removed"}:
            raise TelemetryValidationError(
                f"Invalid lifecycle_status in resources.parquet: {row['lifecycle_status']!r}"
            )

    provenance = tel.get("provenance")
    if not isinstance(provenance, Mapping):
        raise TelemetryValidationError(f"{TELEMETRY_FILE} missing 'provenance' object")
    historical_context = tel.get("historical_context")
    if historical_context is not None and not isinstance(historical_context, Mapping):
        raise TelemetryValidationError(f"{TELEMETRY_FILE} 'historical_context' must be object/null")
    local_lag = tel.get("local_lag")
    if local_lag is not None and not isinstance(local_lag, Mapping):
        raise TelemetryValidationError(f"{TELEMETRY_FILE} 'local_lag' must be object/null")
    limitations = tel.get("limitations")
    if not isinstance(limitations, list) or not all(isinstance(x, str) for x in limitations):
        raise TelemetryValidationError(f"{TELEMETRY_FILE} 'limitations' must be a list of strings")

    reprojected = project_telemetry_from_tables(
        datasets_table=tables[DATASETS_FILE],
        resources_table=tables[RESOURCES_FILE],
        changes_table=tables[CHANGES_FILE],
        artifacts=verified_artifacts,
        provenance=provenance,
        historical_context=historical_context,
        local_lag=local_lag,
        limitations=limitations,
    )

    for section in _PROVENANCE_SECTIONS:
        if tel.get(section) != reprojected.get(section):
            raise TelemetryValidationError(
                f"Reconciliation mismatch in {TELEMETRY_FILE} section '{section}'"
            )

    return {
        "valid": True,
        "as_of": tel["as_of"],
        "telemetry_sha256": tel_sha256,
        "telemetry_size_bytes": len(tel_bytes),
        "pii_scan": "passed",
        "artifacts": verified_artifacts,
    }


def _write_parquet_deterministic(table: pa.Table, path: Path) -> dict[str, Any]:
    pq.write_table(table, path, compression="zstd", use_dictionary=True)
    return {
        "row_count": table.num_rows,
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def build_telemetry(
    *,
    bronze_dir: Path = DEFAULT_STATE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    jul_census_path: Path | None = None,
    jul_candidates_path: Path | None = None,
    oct_catalog_path: Path | None = None,
    previous_bronze_dir: Path | None = None,
    local_manifest_path: Path | None = None,
    snapshot_date: str | None = None,
) -> dict[str, Any]:
    """Build and fail-closed validate the 3 Parquet tables and ``telemetry.json``.

    Outputs are staged in a sibling temporary directory and validated before
    replacing any files inside ``output_dir``. If validation or PII scanning
    fails, existing outputs in ``output_dir`` remain untouched.
    """
    if (jul_census_path is None) != (jul_candidates_path is None):
        raise TelemetryError(
            "Both jul_census_path and jul_candidates_path must be supplied together"
        )

    curr_meta, curr_datasets, curr_resources, local_lag, curr_source = _load_bronze_snapshot(
        bronze_dir,
        snapshot_date_override=snapshot_date,
    )
    if local_manifest_path is not None:
        superseded_path = bronze_dir / "superseded_history.json"
        superseded_history: dict[str, dict[str, Any]] = {}
        if superseded_path.exists():
            raw_superseded, _ = _load_json_with_sha256(superseded_path)
            if isinstance(raw_superseded, Mapping):
                superseded_history = {
                    str(k): dict(v) for k, v in raw_superseded.items() if isinstance(v, Mapping)
                }
        detail_pending = sum(
            1 for d in curr_datasets.values() if d.get("detail_fetch_status") == "pending"
        )
        local_lag = compute_local_lag(
            manifest_path=local_manifest_path,
            curr_resources=curr_resources,
            superseded_history=superseded_history,
            detail_pending_datasets=detail_pending,
        )
        scan_public_record_for_pii(local_lag)

    changes: list[dict[str, Any]] = []
    historical_res_rows: dict[str, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    historical_context: dict[str, Any] | None = None

    jul_loaded: (
        tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any], list[dict[str, Any]]]
        | None
    ) = None
    if jul_census_path is not None and jul_candidates_path is not None:
        jul_loaded = _load_jul_snapshot(jul_census_path, jul_candidates_path)
        sources.extend(jul_loaded[3])
        historical_context = {"census_overlay": jul_loaded[0]["census_overlay"]}

    oct_loaded: tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]] | None = None
    if oct_catalog_path is not None:
        oct_loaded = _load_oct_snapshot(oct_catalog_path)
        sources.append(oct_loaded[2])

    prev_bronze_loaded: (
        tuple[
            dict[str, Any],
            dict[str, dict[str, Any]],
            dict[str, dict[str, Any]],
            dict[str, Any] | None,
            dict[str, Any],
        ]
        | None
    ) = None
    if previous_bronze_dir is not None:
        prev_bronze_loaded = _load_bronze_snapshot(
            previous_bronze_dir,
            source_name="previous_bronze/catalog",
        )
        sources.append(prev_bronze_loaded[4])

    sources.append(curr_source)

    if jul_loaded is not None and oct_loaded is not None:
        jul_meta, jul_datasets, _, _ = jul_loaded
        oct_meta, oct_datasets, _ = oct_loaded
        changes.extend(
            _build_dataset_changes(
                prev_meta=jul_meta,
                curr_meta=oct_meta,
                prev_datasets=jul_datasets,
                curr_datasets=oct_datasets,
                comparability="partial_covered_licenses_only",
                uncovered_license_ids=jul_meta["uncovered_license_ids"],
            )
        )
    elif jul_loaded is not None and prev_bronze_loaded is None:
        jul_meta, jul_datasets, _, _ = jul_loaded
        changes.extend(
            _build_dataset_changes(
                prev_meta=jul_meta,
                curr_meta=curr_meta,
                prev_datasets=jul_datasets,
                curr_datasets=curr_datasets,
                comparability="partial_covered_licenses_only",
                uncovered_license_ids=jul_meta["uncovered_license_ids"],
            )
        )

    if oct_loaded is not None:
        oct_meta, oct_datasets, _ = oct_loaded
        if prev_bronze_loaded is not None:
            prev_meta, prev_datasets, prev_resources, _, _ = prev_bronze_loaded
            changes.extend(
                _build_dataset_changes(
                    prev_meta=oct_meta,
                    curr_meta=prev_meta,
                    prev_datasets=oct_datasets,
                    curr_datasets=prev_datasets,
                    comparability="full_dataset_catalog",
                )
            )
        else:
            changes.extend(
                _build_dataset_changes(
                    prev_meta=oct_meta,
                    curr_meta=curr_meta,
                    prev_datasets=oct_datasets,
                    curr_datasets=curr_datasets,
                    comparability="full_dataset_catalog",
                )
            )

    if prev_bronze_loaded is not None:
        prev_meta, prev_datasets, prev_resources, _, _ = prev_bronze_loaded
        changes.extend(
            _build_dataset_changes(
                prev_meta=prev_meta,
                curr_meta=curr_meta,
                prev_datasets=prev_datasets,
                curr_datasets=curr_datasets,
                comparability="full_dataset_and_resource_catalog",
            )
        )
        res_events, historical_res_rows = _build_resource_changes(
            prev_meta=prev_meta,
            curr_meta=curr_meta,
            prev_resources=prev_resources,
            curr_resources=curr_resources,
            curr_datasets=curr_datasets,
        )
        changes.extend(res_events)

    sorted_datasets = [curr_datasets[pid] for pid in sorted(curr_datasets)]
    merged_resources = {**historical_res_rows, **curr_resources}
    sorted_resources = [
        merged_resources[rid]
        for rid in sorted(merged_resources, key=lambda r: (str(merged_resources[r]["pid"]), r))
    ]
    sorted_changes = sorted(
        changes,
        key=lambda r: (
            str(r["snapshot_from"]),
            str(r["snapshot_to"]),
            str(r["entity_type"]),
            str(r["event_type"]),
            str(r["entity_id"]),
        ),
    )

    datasets_table = _rows_to_table(sorted_datasets, DATASETS_SCHEMA)
    resources_table = _rows_to_table(sorted_resources, RESOURCES_SCHEMA)
    changes_table = _rows_to_table(sorted_changes, CHANGES_SCHEMA)

    _scan_table_for_pii(datasets_table, DATASETS_FILE)
    _scan_table_for_pii(resources_table, RESOURCES_FILE)
    _scan_table_for_pii(changes_table, CHANGES_FILE)

    provenance: dict[str, Any] = {
        "export_sha256": curr_meta.get("export_sha256"),
        "sources": sources,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(dir=output_dir.parent, prefix=".taic-telemetry-stage-"))
    try:
        artifacts = {
            DATASETS_FILE: _write_parquet_deterministic(datasets_table, stage_dir / DATASETS_FILE),
            RESOURCES_FILE: _write_parquet_deterministic(
                resources_table, stage_dir / RESOURCES_FILE
            ),
            CHANGES_FILE: _write_parquet_deterministic(changes_table, stage_dir / CHANGES_FILE),
        }

        # Read back the written Parquet tables so telemetry.json is strictly
        # projected from the serialized public artifacts.
        tel_payload = project_telemetry_from_tables(
            datasets_table=pq.read_table(stage_dir / DATASETS_FILE),
            resources_table=pq.read_table(stage_dir / RESOURCES_FILE),
            changes_table=pq.read_table(stage_dir / CHANGES_FILE),
            artifacts=artifacts,
            provenance=provenance,
            historical_context=historical_context,
            local_lag=local_lag,
        )
        scan_public_record_for_pii(tel_payload)
        tel_bytes = _serialize_telemetry(tel_payload)
        if len(tel_bytes) >= MAX_TELEMETRY_BYTES:
            raise TelemetryValidationError(
                f"{TELEMETRY_FILE} size {len(tel_bytes)} bytes exceeds limit "
                f"(< {MAX_TELEMETRY_BYTES})"
            )
        (stage_dir / TELEMETRY_FILE).write_bytes(tel_bytes)

        report = validate_telemetry_bundle(stage_dir)

        output_dir.mkdir(parents=True, exist_ok=True)
        for filename in (*PARQUET_FILES, TELEMETRY_FILE):
            os.replace(stage_dir / filename, output_dir / filename)
        return report
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
