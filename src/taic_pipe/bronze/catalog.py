"""Incremental TAIC public catalog sync engine (TAI-689).

Fetches TAIC's unauthenticated public catalog endpoints:
- ``dataset.search.export`` (single-request full catalog list)
- ``dataset.info?id=<pid>`` (resumable, rate-limited detail fetcher)

All records pass ``taic_pipe.pii`` allow-listing, free-text redaction, and
fail-closed ``scan_public_record_for_pii()`` verification in memory before any
state file is written to disk. Raw unfiltered ``dataset.info`` responses are
never persisted.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from taic_pipe.pii import (
    PiiLeakError,
    redact_text,
    sanitize_dataset_info,
    scan_public_record_for_pii,
)
from taic_pipe.rights import classify_license

API_ROOT: Final[str] = "https://taic.moda.gov.tw/api/v1"
EXPORT_ENDPOINT: Final[str] = f"{API_ROOT}/dataset.search.export"
INFO_ENDPOINT: Final[str] = f"{API_ROOT}/dataset.info"
USER_AGENT: Final[str] = (
    "taiwaneval-taic-pipe/0.1 (+https://github.com/taiwaneval/taic-medallion-pipeline)"
)
DEFAULT_STATE_DIR: Final[Path] = Path("data/bronze/catalog")
DEFAULT_RATE_LIMIT: Final[float] = 1.0
MAX_RATE_LIMIT: Final[float] = 1.0
DEFAULT_TIMEOUT_SECONDS: Final[float] = 60.0
DEFAULT_MAX_RETRIES: Final[int] = 3
DEFAULT_BACKOFF_BASE_SECONDS: Final[float] = 2.0
DEFAULT_BACKOFF_MAX_SECONDS: Final[float] = 60.0
DEFAULT_CHECKPOINT_EVERY: Final[int] = 25
SCHEMA_VERSION: Final[int] = 1

_DEFAULT_TZ: Final = ZoneInfo("Asia/Taipei")
_UUID_RE: Final = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_SIZE_RE: Final = re.compile(
    r"^\s*([\d,]+(?:\.\d+)?)\s*(B|KB|KIB|MB|MIB|GB|GIB|TB|TIB|BYTES?)\s*$",
    re.IGNORECASE,
)
_OFFSET_RE: Final = re.compile(r"^([+-])(\d{2}):?(\d{2})$")
_SIZE_MULTIPLIERS: Final[dict[str, int]] = {
    "B": 1,
    "BYTE": 1,
    "BYTES": 1,
    "KB": 1024,
    "KIB": 1024,
    "MB": 1024**2,
    "MIB": 1024**2,
    "GB": 1024**3,
    "GIB": 1024**3,
    "TB": 1024**4,
    "TIB": 1024**4,
}
_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})

_EXPORT_FIELDS: Final[dict[str, str]] = {
    "pid": "資料集識別碼",
    "title": "資料集名稱",
    "description": "資料集描述",
    "keywords": "關鍵字",
    "size": "資料集檔案大小",
    "license_name": "授權方式",
    "od_type": "是否為開放資料",
    "org_name": "資料提供機關",
    "created": "上架時間",
    "modified": "最近修改時間",
}

_DATASET_LICENSE_FIELDS: Final[tuple[str, ...]] = (
    "license_category",
    "allow_public",
    "export_license_name",
    "export_od_type",
)
_DATASET_DETAIL_LICENSE_FIELDS: Final[tuple[str, ...]] = (
    "license_id",
    "license_name",
    "od_type",
)
_DATASET_METADATA_FIELDS: Final[tuple[str, ...]] = (
    "export_modified_at",
    "export_size_bytes",
    "title",
    "description",
    "org_name",
)
_DATASET_DETAIL_METADATA_FIELDS: Final[tuple[str, ...]] = (
    "changed",
    "metadata_changed",
    "all_size",
    "official_all_token_count",
)
_RESOURCE_CONTENT_FIELDS: Final[tuple[str, ...]] = (
    "hash",
    "json_size",
    "official_token_count",
    "size",
)


class CatalogError(RuntimeError):
    """Base error raised by the TAIC catalog sync engine."""


class CatalogParseError(CatalogError):
    """Raised when an upstream response or manifest cannot be parsed safely."""


class CircuitBreakerError(CatalogError):
    """Raised when ``dataset.search.export`` drops by more than 10% vs prior state."""


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _format_utc_iso(value: dt.datetime) -> str:
    utc_dt = value.astimezone(dt.UTC)
    return utc_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_tzinfo(timezone_value: Any, timezone_type: Any) -> dt.tzinfo:
    if not isinstance(timezone_value, str) or not timezone_value.strip():
        return _DEFAULT_TZ
    tz_str = timezone_value.strip()
    if timezone_type == 1:
        match = _OFFSET_RE.match(tz_str)
        if not match:
            raise CatalogParseError(f"Unsupported timezone offset format: {tz_str!r}")
        sign = 1 if match.group(1) == "+" else -1
        hours = int(match.group(2))
        minutes = int(match.group(3))
        return dt.timezone(dt.timedelta(hours=sign * hours, minutes=sign * minutes))
    try:
        return ZoneInfo(tz_str)
    except ZoneInfoNotFoundError as exc:
        match = _OFFSET_RE.match(tz_str)
        if match:
            sign = 1 if match.group(1) == "+" else -1
            return dt.timezone(
                dt.timedelta(hours=sign * int(match.group(2)), minutes=sign * int(match.group(3)))
            )
        raise CatalogParseError(f"Unknown timezone name: {tz_str!r}") from exc


def _parse_datetime_string(raw: str, default_tz: dt.tzinfo) -> dt.datetime:
    text = raw.strip()
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = dt.datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise CatalogParseError(f"Invalid datetime string: {raw!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=default_tz)
    return parsed


def parse_php_datetime(value: Any) -> str | None:
    """Parse a PHP ``DateTime`` dict or ISO/space-separated timestamp to UTC ISO-8601."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        return _format_utc_iso(_parse_datetime_string(stripped, _DEFAULT_TZ))
    if isinstance(value, Mapping):
        date_raw = value.get("date")
        if not isinstance(date_raw, str) or not date_raw.strip():
            raise CatalogParseError("PHP DateTime dict missing non-empty 'date' field")
        tzinfo = _parse_tzinfo(value.get("timezone"), value.get("timezone_type"))
        return _format_utc_iso(_parse_datetime_string(date_raw, tzinfo))
    raise CatalogParseError(f"Unsupported datetime value type: {type(value).__name__}")


def parse_size_to_bytes(value: Any) -> int | None:
    """Parse human-readable size strings (B/KB/MB/GB/TB) or ints into integer bytes."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise CatalogParseError("Boolean value is not a valid byte size")
    if isinstance(value, int):
        if value < 0:
            raise CatalogParseError(f"Negative byte size is invalid: {value}")
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        match = _SIZE_RE.match(stripped)
        if not match:
            raise CatalogParseError(f"Invalid size string: {value!r}")
        number = float(match.group(1).replace(",", ""))
        unit = match.group(2).upper()
        multiplier = _SIZE_MULTIPLIERS[unit]
        return round(number * multiplier)
    raise CatalogParseError(f"Unsupported size value type: {type(value).__name__}")


def coerce_optional_int(value: Any) -> int | None:
    """Coerce dirty TAIC numeric fields (``int``/``str``/``float``) to ``int | None``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        stripped = value.strip().replace(",", "")
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            try:
                parsed = float(stripped)
            except ValueError:
                return None
            return int(parsed) if parsed.is_integer() else None
    return None


def extract_resource_key(rid: Any) -> str | None:
    """Return the exact snapshot filename join key ``rid[6:]`` when valid."""
    if not isinstance(rid, str):
        return None
    cleaned = rid.strip()
    if len(cleaned) <= 6:
        return None
    return cleaned[6:]


def _normalize_hash(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned or None


def _normalize_text_field(value: Any, *, redact: bool = False) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return redact_text(text) if redact else text


def _normalize_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def parse_export_bytes(raw_bytes: bytes) -> tuple[str, int, dict[str, dict[str, Any]]]:
    """Parse raw ``dataset.search.export`` bytes in memory and redact free-text fields.

    Returns ``(export_sha256, distinct_dataset_count, datasets_by_pid)``.
    """
    export_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CatalogParseError("dataset.search.export did not return valid UTF-8 JSON") from exc

    if not isinstance(decoded, list) or not decoded:
        raise CatalogParseError("dataset.search.export must return a non-empty JSON list")

    datasets: dict[str, dict[str, Any]] = {}
    for row in decoded:
        if not isinstance(row, Mapping):
            raise CatalogParseError("dataset.search.export contained a non-object entry")
        raw_pid = row.get(_EXPORT_FIELDS["pid"])
        if not isinstance(raw_pid, str) or not _UUID_RE.fullmatch(raw_pid.strip()):
            raise CatalogParseError("dataset.search.export entry missing valid dataset UUID")
        pid = raw_pid.strip().lower()
        if pid in datasets:
            continue

        size_raw = _normalize_optional_str(row.get(_EXPORT_FIELDS["size"]))
        size_bytes = parse_size_to_bytes(row.get(_EXPORT_FIELDS["size"]))
        export_license_name = _normalize_optional_str(row.get(_EXPORT_FIELDS["license_name"]))
        export_od_type = _normalize_optional_str(row.get(_EXPORT_FIELDS["od_type"]))
        rights = classify_license(
            license_name=export_license_name,
            license_id=None,
            od_type=export_od_type,
        )

        record: dict[str, Any] = {
            "pid": pid,
            "title": _normalize_text_field(row.get(_EXPORT_FIELDS["title"]), redact=True),
            "description": _normalize_text_field(
                row.get(_EXPORT_FIELDS["description"]), redact=True
            ),
            "keywords": _normalize_text_field(row.get(_EXPORT_FIELDS["keywords"]), redact=True),
            "org_name": _normalize_text_field(row.get(_EXPORT_FIELDS["org_name"]), redact=True),
            "export_size_raw": size_raw,
            "export_size_bytes": size_bytes,
            "export_license_name": export_license_name,
            "export_od_type": export_od_type,
            "export_created_at": parse_php_datetime(row.get(_EXPORT_FIELDS["created"])),
            "export_modified_at": parse_php_datetime(row.get(_EXPORT_FIELDS["modified"])),
            "license_category": rights.license_category,
            "allow_public": rights.allow_public,
        }
        scan_public_record_for_pii(record)
        datasets[pid] = record

    return export_sha256, len(datasets), datasets


def normalize_dataset_detail(
    export_row: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    fetched_at: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Sanitize a raw ``dataset.info`` payload and build typed dataset/resource records."""
    sanitized = sanitize_dataset_info(payload)

    effective_license_name = _normalize_optional_str(sanitized.get("license_name"))
    if effective_license_name is None:
        effective_license_name = export_row.get("export_license_name")
    effective_license_id = _normalize_optional_str(sanitized.get("license_id"))
    effective_od_type = _normalize_optional_str(sanitized.get("od_type"))
    if effective_od_type is None:
        effective_od_type = export_row.get("export_od_type")

    rights = classify_license(
        license_name=effective_license_name,
        license_id=effective_license_id,
        od_type=effective_od_type,
    )

    pid = str(export_row["pid"])
    dataset_record: dict[str, Any] = {
        **export_row,
        "pid": pid,
        "title": sanitized.get("title") or export_row.get("title", ""),
        "description": sanitized.get("description")
        if "description" in sanitized and sanitized.get("description") is not None
        else export_row.get("description", ""),
        "org_name": sanitized.get("org_name") or export_row.get("org_name", ""),
        "gov_type": _normalize_optional_str(sanitized.get("gov_type")),
        "license_id": effective_license_id,
        "license_name": _normalize_optional_str(sanitized.get("license_name")),
        "license_effective_date": _normalize_optional_str(sanitized.get("license_effective_date")),
        "od_type": _normalize_optional_str(sanitized.get("od_type")),
        "application_tag": sanitized.get("application_tag"),
        "language_tag": sanitized.get("language_tag"),
        "textual_tag": sanitized.get("textual_tag"),
        "release_year_start": sanitized.get("release_year_start"),
        "release_year_end": sanitized.get("release_year_end"),
        "coverage_temporal_start": sanitized.get("coverage_temporal_start"),
        "coverage_temporal_end": sanitized.get("coverage_temporal_end"),
        "coverage_spatial": sanitized.get("coverage_spatial"),
        "all_size": coerce_optional_int(sanitized.get("all_size")),
        "official_all_token_count": coerce_optional_int(sanitized.get("all_token_count")),
        "created": parse_php_datetime(sanitized.get("created")),
        "changed": parse_php_datetime(sanitized.get("changed")),
        "metadata_changed": parse_php_datetime(sanitized.get("metadata_changed")),
        "url": _normalize_optional_str(sanitized.get("url")),
        "license_category": rights.license_category,
        "allow_public": rights.allow_public,
        "detail_fetch_status": "ok",
        "detail_fetch_error": None,
        "detail_fetched_at": fetched_at,
        "resource_count": 0,
    }

    resources: list[dict[str, Any]] = []
    for raw_resource in sanitized.get("resources", []):
        rid = _normalize_optional_str(raw_resource.get("rid")) or _normalize_optional_str(
            raw_resource.get("id")
        )
        if rid is None:
            continue
        resource_record: dict[str, Any] = {
            "pid": pid,
            "rid": rid,
            "resource_key": extract_resource_key(rid),
            "name": raw_resource.get("name") or "",
            "description": raw_resource.get("description") or "",
            "file_format": _normalize_optional_str(
                raw_resource.get("file_format") or raw_resource.get("format")
            ),
            "size": coerce_optional_int(raw_resource.get("size")),
            "hash": _normalize_hash(raw_resource.get("hash")),
            "json_path": _normalize_optional_str(raw_resource.get("json_path")),
            "json_size": coerce_optional_int(raw_resource.get("json_size")),
            "official_token_count": coerce_optional_int(raw_resource.get("token_count")),
            "queue_status": _normalize_optional_str(raw_resource.get("queue_status")),
            "queue_retry_count": coerce_optional_int(raw_resource.get("queue_retry_count")),
            "created": parse_php_datetime(raw_resource.get("created")),
            "changed": parse_php_datetime(raw_resource.get("changed")),
            "metadata_changed": parse_php_datetime(raw_resource.get("metadata_changed")),
            "last_modified": parse_php_datetime(raw_resource.get("last_modified")),
            "url": _normalize_optional_str(raw_resource.get("url")),
            "license_category": rights.license_category,
            "allow_public": rights.allow_public,
        }
        resources.append(resource_record)

    resources.sort(key=lambda r: (str(r["pid"]), str(r["rid"])))
    dataset_record["resource_count"] = len(resources)

    scan_public_record_for_pii(dataset_record)
    scan_public_record_for_pii(resources)
    return dataset_record, resources


def _pending_dataset_record(export_row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **export_row,
        "gov_type": None,
        "license_id": None,
        "license_name": None,
        "license_effective_date": None,
        "od_type": None,
        "application_tag": None,
        "language_tag": None,
        "textual_tag": None,
        "release_year_start": None,
        "release_year_end": None,
        "coverage_temporal_start": None,
        "coverage_temporal_end": None,
        "coverage_spatial": None,
        "all_size": None,
        "official_all_token_count": None,
        "created": None,
        "changed": None,
        "metadata_changed": None,
        "url": None,
        "detail_fetch_status": "pending",
        "detail_fetch_error": None,
        "detail_fetched_at": None,
        "resource_count": 0,
    }


def _needs_detail_refresh(
    prev: Mapping[str, Any] | None,
    export_row: Mapping[str, Any],
) -> bool:
    if prev is None:
        return True
    if prev.get("detail_fetch_status") != "ok":
        return True
    return any(
        prev.get(field) != export_row.get(field)
        for field in (
            "export_modified_at",
            "export_size_bytes",
            "export_license_name",
            "export_od_type",
        )
    )


def _check_circuit_breaker(prev_count: int | None, current_count: int) -> None:
    if prev_count is None or prev_count <= 0:
        return
    if current_count < prev_count and (prev_count - current_count) * 10 > prev_count:
        drop_pct = ((prev_count - current_count) / prev_count) * 100.0
        raise CircuitBreakerError(
            f"Export dataset count dropped from {prev_count} to {current_count} "
            f"(-{drop_pct:.2f}%, exceeding 10% circuit breaker threshold). "
            "Existing catalog state was left untouched."
        )


def compute_snapshot_diff(
    *,
    prev_datasets: Mapping[str, Mapping[str, Any]],
    curr_datasets: Mapping[str, Mapping[str, Any]],
    prev_resources: Mapping[str, Mapping[str, Any]],
    curr_resources: Mapping[str, Mapping[str, Any]],
    is_initial_snapshot: bool = False,
) -> dict[str, Any]:
    """Compute dataset- and resource-level diffs including ``superseded`` ID replacements."""
    if is_initial_snapshot:
        return {
            "is_initial_snapshot": True,
            "datasets": {
                "added": [],
                "removed": [],
                "license_changed": [],
                "metadata_updated": [],
            },
            "resources": {
                "added": [],
                "removed": [],
                "content_changed": [],
            },
            "superseded": [],
            "counts": {
                "baseline_datasets": len(curr_datasets),
                "baseline_resources": len(curr_resources),
                "datasets_added": 0,
                "datasets_removed": 0,
                "datasets_license_changed": 0,
                "datasets_metadata_updated": 0,
                "resources_added": 0,
                "resources_removed": 0,
                "resources_content_changed": 0,
                "resources_superseded": 0,
            },
        }

    prev_pids = set(prev_datasets)
    curr_pids = set(curr_datasets)
    ds_added = [{"pid": pid} for pid in sorted(curr_pids - prev_pids)]
    ds_removed = [{"pid": pid} for pid in sorted(prev_pids - curr_pids)]
    ds_license_changed: list[dict[str, Any]] = []
    ds_metadata_updated: list[dict[str, Any]] = []

    for pid in sorted(prev_pids & curr_pids):
        prev_ds = prev_datasets[pid]
        curr_ds = curr_datasets[pid]
        both_detailed = (
            prev_ds.get("detail_fetch_status") == "ok"
            and curr_ds.get("detail_fetch_status") == "ok"
        )
        license_fields = (
            _DATASET_LICENSE_FIELDS + _DATASET_DETAIL_LICENSE_FIELDS
            if both_detailed
            else _DATASET_LICENSE_FIELDS
        )
        changed_license = [f for f in license_fields if prev_ds.get(f) != curr_ds.get(f)]
        if changed_license:
            ds_license_changed.append(
                {
                    "pid": pid,
                    "changed_fields": changed_license,
                    "before": {f: prev_ds.get(f) for f in changed_license},
                    "after": {f: curr_ds.get(f) for f in changed_license},
                }
            )

        meta_fields = (
            _DATASET_METADATA_FIELDS + _DATASET_DETAIL_METADATA_FIELDS
            if both_detailed
            else _DATASET_METADATA_FIELDS
        )
        changed_meta = [f for f in meta_fields if prev_ds.get(f) != curr_ds.get(f)]
        if changed_meta:
            ds_metadata_updated.append({"pid": pid, "changed_fields": changed_meta})

    prev_rids = set(prev_resources)
    curr_rids = set(curr_resources)
    added_rids = sorted(curr_rids - prev_rids)
    removed_rids = sorted(prev_rids - curr_rids)

    added_by_hash: dict[str, list[dict[str, Any]]] = {}
    for rid in added_rids:
        row = curr_resources[rid]
        digest = _normalize_hash(row.get("hash"))
        if digest is not None:
            added_by_hash.setdefault(digest, []).append(dict(row))

    superseded: list[dict[str, Any]] = []
    res_removed: list[dict[str, Any]] = []
    for old_rid in removed_rids:
        old_row = prev_resources[old_rid]
        old_pid = old_row.get("pid")
        old_hash = _normalize_hash(old_row.get("hash"))
        replacement: dict[str, Any] | None = None
        if old_hash is not None:
            candidates = added_by_hash.get(old_hash, [])
            if candidates:
                same_pid = [c for c in candidates if c.get("pid") == old_pid]
                replacement = same_pid[0] if same_pid else candidates[0]

        superseded_by_rid = str(replacement["rid"]) if replacement is not None else None
        removed_entry: dict[str, Any] = {
            "rid": old_rid,
            "resource_key": old_row.get("resource_key") or extract_resource_key(old_rid),
            "pid": old_pid,
            "hash": old_hash,
            "superseded_by_rid": superseded_by_rid,
        }
        res_removed.append(removed_entry)

        if replacement is not None:
            new_rid = str(replacement["rid"])
            new_pid = replacement.get("pid")
            superseded.append(
                {
                    "old_rid": old_rid,
                    "old_resource_key": removed_entry["resource_key"],
                    "old_pid": old_pid,
                    "superseded_by_rid": new_rid,
                    "superseded_by_resource_key": replacement.get("resource_key")
                    or extract_resource_key(new_rid),
                    "new_pid": new_pid,
                    "hash": old_hash,
                    "same_dataset": old_pid == new_pid,
                }
            )

    res_added = [
        {
            "rid": rid,
            "resource_key": curr_resources[rid].get("resource_key") or extract_resource_key(rid),
            "pid": curr_resources[rid].get("pid"),
            "hash": _normalize_hash(curr_resources[rid].get("hash")),
        }
        for rid in added_rids
    ]

    res_content_changed: list[dict[str, Any]] = []
    for rid in sorted(prev_rids & curr_rids):
        prev_r = prev_resources[rid]
        curr_r = curr_resources[rid]
        changed = [f for f in _RESOURCE_CONTENT_FIELDS if prev_r.get(f) != curr_r.get(f)]
        if changed:
            res_content_changed.append(
                {
                    "rid": rid,
                    "resource_key": curr_r.get("resource_key") or extract_resource_key(rid),
                    "pid": curr_r.get("pid"),
                    "changed_fields": changed,
                }
            )

    return {
        "is_initial_snapshot": False,
        "datasets": {
            "added": ds_added,
            "removed": ds_removed,
            "license_changed": ds_license_changed,
            "metadata_updated": ds_metadata_updated,
        },
        "resources": {
            "added": res_added,
            "removed": res_removed,
            "content_changed": res_content_changed,
        },
        "superseded": superseded,
        "counts": {
            "datasets_added": len(ds_added),
            "datasets_removed": len(ds_removed),
            "datasets_license_changed": len(ds_license_changed),
            "datasets_metadata_updated": len(ds_metadata_updated),
            "resources_added": len(res_added),
            "resources_removed": len(res_removed),
            "resources_content_changed": len(res_content_changed),
            "resources_superseded": len(superseded),
        },
    }


def _load_local_manifest(path: Path) -> tuple[str, dict[str, str | None]]:
    file_bytes = path.read_bytes()
    if path.suffix.lower() == ".gz" or file_bytes.startswith(b"\x1f\x8b"):
        try:
            raw_bytes = gzip.decompress(file_bytes)
        except (OSError, EOFError) as exc:
            raise CatalogParseError(f"Local manifest is not valid gzip data: {path}") from exc
    else:
        raw_bytes = file_bytes
    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CatalogParseError(f"Local manifest is not valid UTF-8 JSON: {path}") from exc

    items: Any
    if isinstance(decoded, list):
        items = decoded
    elif isinstance(decoded, Mapping):
        for key in ("files", "resources", "entries", "items"):
            if isinstance(decoded.get(key), list):
                items = decoded[key]
                break
        else:
            raise CatalogParseError(
                "Local manifest object must contain a list under 'files', 'resources', "
                "'entries', or 'items'"
            )
    else:
        raise CatalogParseError("Local manifest must be a JSON array or object")

    local_entries: dict[str, str | None] = {}
    for entry in items:
        if not isinstance(entry, Mapping):
            raise CatalogParseError("Local manifest entries must be JSON objects")
        raw_key = entry.get("resource_key")
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise CatalogParseError("Local manifest entry missing non-empty 'resource_key'")
        key = raw_key.strip()
        digest = _normalize_hash(entry.get("hash") or entry.get("sha1"))
        local_entries[key] = digest

    return manifest_sha256, local_entries


def compute_local_lag(
    *,
    manifest_path: Path,
    curr_resources: Mapping[str, Mapping[str, Any]],
    superseded_history: Mapping[str, Mapping[str, Any]],
    detail_pending_datasets: int,
) -> dict[str, Any]:
    """Compare a local snapshot manifest (ID + hash only) against the current catalog."""
    manifest_sha256, local_entries = _load_local_manifest(manifest_path)

    catalog_by_key: dict[str, Mapping[str, Any]] = {}
    current_hashes: set[str] = set()
    catalog_official_tokens_total = 0
    catalog_resources_missing_token_count = 0

    for resource in curr_resources.values():
        key = resource.get("resource_key")
        if isinstance(key, str) and key:
            catalog_by_key[key] = resource
        digest = _normalize_hash(resource.get("hash"))
        if digest is not None:
            current_hashes.add(digest)
        tokens = coerce_optional_int(resource.get("official_token_count"))
        if tokens is None:
            catalog_resources_missing_token_count += 1
        else:
            catalog_official_tokens_total += tokens

    superseded_old_keys = {
        str(entry["old_resource_key"])
        for entry in superseded_history.values()
        if isinstance(entry.get("old_resource_key"), str) and entry["old_resource_key"]
    }

    catalog_keys = set(catalog_by_key)
    local_keys = set(local_entries)
    matched_keys = catalog_keys & local_keys
    missing_keys = catalog_keys - local_keys
    local_only_keys = local_keys - catalog_keys

    hash_mismatches_count = 0
    for key in matched_keys:
        local_hash = local_entries[key]
        catalog_hash = _normalize_hash(catalog_by_key[key].get("hash"))
        if local_hash is not None and catalog_hash is not None and local_hash != catalog_hash:
            hash_mismatches_count += 1

    missing_official_token_count = 0
    missing_resources_without_token_count = 0
    for key in missing_keys:
        tokens = coerce_optional_int(catalog_by_key[key].get("official_token_count"))
        if tokens is None:
            missing_resources_without_token_count += 1
        else:
            missing_official_token_count += tokens

    local_superseded_count = 0
    local_removed_count = 0
    for key in local_only_keys:
        local_hash = local_entries[key]
        if key in superseded_old_keys or (local_hash is not None and local_hash in current_hashes):
            local_superseded_count += 1
        else:
            local_removed_count += 1

    catalog_total = len(catalog_keys)
    missing_count = len(missing_keys)
    return {
        "local_manifest_sha256": manifest_sha256,
        "catalog_resources_total": catalog_total,
        "catalog_official_tokens_total": catalog_official_tokens_total,
        "catalog_resources_missing_token_count": catalog_resources_missing_token_count,
        "local_files_total": len(local_keys),
        "matched_files_count": len(matched_keys),
        "hash_mismatches_count": hash_mismatches_count,
        "missing_files_count": missing_count,
        "missing_files_ratio": round(missing_count / catalog_total, 6) if catalog_total else None,
        "missing_official_token_count": missing_official_token_count,
        "missing_resources_without_token_count": missing_resources_without_token_count,
        "missing_official_token_ratio": (
            round(missing_official_token_count / catalog_official_tokens_total, 6)
            if catalog_official_tokens_total
            else None
        ),
        "local_only_files_count": len(local_only_keys),
        "local_superseded_count": local_superseded_count,
        "local_removed_count": local_removed_count,
        "detail_fetch_pending_datasets": detail_pending_datasets,
    }


def create_http_client(*, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> httpx.Client:
    """Create an ``httpx.Client`` with full TLS verification and identifiable UA."""
    return httpx.Client(
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
        timeout=timeout,
    )


class _RateLimiter:
    def __init__(
        self,
        *,
        rate_limit: float,
        monotonic: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> None:
        if rate_limit <= 0 or rate_limit > MAX_RATE_LIMIT:
            raise ValueError(f"rate_limit must be in (0, {MAX_RATE_LIMIT}], got {rate_limit}")
        self._min_interval = 1.0 / rate_limit
        self._monotonic = monotonic
        self._sleep = sleep
        self._last_request_at: float | None = None

    def wait(self) -> None:
        if self._last_request_at is not None:
            elapsed = self._monotonic() - self._last_request_at
            remaining = self._min_interval - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_at = self._monotonic()


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        delay = float(raw.strip())
    except ValueError:
        return None
    return delay if delay > 0 else None


def _request_with_retry(
    client: httpx.Client,
    url: str,
    *,
    params: Mapping[str, str] | None,
    limiter: _RateLimiter,
    max_retries: int,
    backoff_base_seconds: float,
    backoff_max_seconds: float,
    sleep: Callable[[float], None],
) -> tuple[bytes | None, str | None]:
    last_error: str | None = None
    for attempt in range(max_retries + 1):
        limiter.wait()
        try:
            response = client.get(url, params=params)
        except httpx.TimeoutException:
            last_error = "timeout"
        except httpx.TransportError as exc:
            last_error = f"transport_{type(exc).__name__.lower()}"
        else:
            if response.status_code == 200:
                return response.content, None
            last_error = f"http_{response.status_code}"
            if response.status_code not in _RETRYABLE_STATUS_CODES or attempt >= max_retries:
                return None, last_error
            retry_after = _parse_retry_after(response.headers)
            delay = min(backoff_base_seconds * (2**attempt), backoff_max_seconds)
            sleep(max(delay, retry_after or 0.0))
            continue

        if attempt >= max_retries:
            return None, last_error
        delay = min(backoff_base_seconds * (2**attempt), backoff_max_seconds)
        sleep(delay)

    return None, last_error or "unknown_error"


def _atomic_write_json(path: Path, payload: Any) -> None:
    scan_public_record_for_pii(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _read_json_if_exists(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load_prior_state(
    state_dir: Path,
) -> tuple[
    dict[str, Any] | None,
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    state_path = state_dir / "state.json"
    if not state_path.exists():
        return None, {}, {}, {}
    state = json.loads(state_path.read_text(encoding="utf-8"))
    datasets_list: list[dict[str, Any]] = _read_json_if_exists(state_dir / "datasets.json", [])
    resources_list: list[dict[str, Any]] = _read_json_if_exists(state_dir / "resources.json", [])
    superseded_history: dict[str, dict[str, Any]] = _read_json_if_exists(
        state_dir / "superseded_history.json", {}
    )
    prev_datasets = {str(row["pid"]): row for row in datasets_list if row.get("pid")}
    prev_resources = {str(row["rid"]): row for row in resources_list if row.get("rid")}
    return state, prev_datasets, prev_resources, superseded_history


def _persist_state(
    *,
    state_dir: Path,
    export_sha256: str,
    export_record_count: int,
    export_at: str,
    curr_datasets: Mapping[str, Mapping[str, Any]],
    curr_resources: Mapping[str, Mapping[str, Any]],
    diff: Mapping[str, Any],
    superseded_history: Mapping[str, Mapping[str, Any]],
    local_lag: Mapping[str, Any] | None,
    info_requests_made: int,
    info_succeeded_this_run: int,
    info_failed_this_run: int,
    is_initial_snapshot: bool,
) -> dict[str, Any]:
    datasets_sorted = [dict(curr_datasets[pid]) for pid in sorted(curr_datasets)]
    resources_sorted = [
        dict(curr_resources[rid])
        for rid in sorted(curr_resources, key=lambda r: (str(curr_resources[r]["pid"]), r))
    ]
    detail_fetched_count = sum(1 for d in datasets_sorted if d.get("detail_fetch_status") == "ok")
    detail_error_count = sum(1 for d in datasets_sorted if d.get("detail_fetch_status") == "error")
    detail_pending_count = sum(
        1 for d in datasets_sorted if d.get("detail_fetch_status") == "pending"
    )
    state_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "last_sync_at": _utc_now_iso(),
        "last_successful_export_at": export_at,
        "export_sha256": export_sha256,
        "export_record_count": export_record_count,
        "detail_fetched_count": detail_fetched_count,
        "detail_error_count": detail_error_count,
        "detail_pending_count": detail_pending_count,
        "resource_count": len(resources_sorted),
        "info_requests_made": info_requests_made,
        "info_succeeded_this_run": info_succeeded_this_run,
        "info_failed_this_run": info_failed_this_run,
        "is_initial_snapshot": is_initial_snapshot,
        "diff_counts": diff["counts"],
        "local_lag": dict(local_lag) if local_lag is not None else None,
    }

    _atomic_write_json(state_dir / "datasets.json", datasets_sorted)
    _atomic_write_json(state_dir / "resources.json", resources_sorted)
    _atomic_write_json(state_dir / "diff.json", dict(diff))
    _atomic_write_json(state_dir / "superseded_history.json", dict(superseded_history))
    _atomic_write_json(state_dir / "state.json", state_payload)
    return state_payload


def _group_resources_by_pid(
    resources: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in resources.values():
        grouped.setdefault(str(row["pid"]), []).append(dict(row))
    return grouped


def _order_refresh_queue(
    export_datasets: Mapping[str, Mapping[str, Any]],
    prev_datasets: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    unseen: list[str] = []
    changed: list[str] = []
    errored: list[str] = []
    for pid in sorted(export_datasets):
        prev = prev_datasets.get(pid)
        if prev is None or prev.get("detail_fetch_status") == "pending":
            unseen.append(pid)
        elif prev.get("detail_fetch_status") == "error":
            errored.append(pid)
        elif _needs_detail_refresh(prev, export_datasets[pid]):
            changed.append(pid)
    # Prioritize unseen and changed datasets so a persistently broken pid never
    # starves healthy records across capped batches.
    return unseen + changed + errored


def _parse_dataset_info_payload(raw_bytes: bytes) -> tuple[dict[str, Any] | None, str | None]:
    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, "invalid_json"
    if not isinstance(decoded, Mapping):
        return None, "invalid_payload_shape"
    if "success" in decoded:
        if not decoded.get("success"):
            return None, "api_unsuccessful"
        payload = decoded.get("payload")
        if not isinstance(payload, Mapping):
            return None, "missing_payload"
        return dict(payload), None
    return dict(decoded), None


def _merge_superseded_history(
    existing: Mapping[str, Mapping[str, Any]],
    superseded_entries: Sequence[Mapping[str, Any]],
    *,
    detected_at: str,
) -> dict[str, dict[str, Any]]:
    merged = {k: dict(v) for k, v in existing.items()}
    for entry in superseded_entries:
        old_rid = str(entry["old_rid"])
        merged[old_rid] = {**entry, "detected_at": detected_at}
    return merged


def sync_catalog(
    *,
    state_dir: Path = DEFAULT_STATE_DIR,
    rate_limit: float = DEFAULT_RATE_LIMIT,
    max_requests: int | None = None,
    local_manifest: Path | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
    backoff_max_seconds: float = DEFAULT_BACKOFF_MAX_SECONDS,
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    client: httpx.Client | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run one incremental TAIC catalog sync and persist sanitized bronze state."""
    if rate_limit <= 0 or rate_limit > MAX_RATE_LIMIT:
        raise ValueError(f"rate_limit must be in (0, {MAX_RATE_LIMIT}], got {rate_limit}")
    if max_requests is not None and max_requests < 0:
        raise ValueError(f"max_requests must be >= 0, got {max_requests}")
    if checkpoint_every < 1:
        raise ValueError(f"checkpoint_every must be >= 1, got {checkpoint_every}")

    prior_state, prev_datasets, prev_resources, prior_superseded = _load_prior_state(state_dir)
    is_initial_snapshot = prior_state is None
    prev_export_count = (
        coerce_optional_int(prior_state.get("export_record_count"))
        if prior_state is not None
        else None
    )
    limiter = _RateLimiter(rate_limit=rate_limit, monotonic=monotonic, sleep=sleep)
    owns_client = client is None
    active_client = client if client is not None else create_http_client(timeout=timeout)
    export_at = _utc_now_iso()

    try:
        export_bytes, export_error = _request_with_retry(
            active_client,
            EXPORT_ENDPOINT,
            params=None,
            limiter=limiter,
            max_retries=max_retries,
            backoff_base_seconds=backoff_base_seconds,
            backoff_max_seconds=backoff_max_seconds,
            sleep=sleep,
        )
        if export_bytes is None:
            raise CatalogError(f"Failed to fetch dataset.search.export ({export_error})")

        export_sha256, export_record_count, export_datasets = parse_export_bytes(export_bytes)
        # Circuit breaker runs BEFORE any write or state mutation.
        _check_circuit_breaker(prev_export_count, export_record_count)

        prev_resources_by_pid = _group_resources_by_pid(prev_resources)
        curr_datasets: dict[str, dict[str, Any]] = {}
        curr_resources: dict[str, dict[str, Any]] = {}
        for pid, export_row in export_datasets.items():
            prev_ds = prev_datasets.get(pid)
            if prev_ds is None:
                curr_datasets[pid] = _pending_dataset_record(export_row)
            else:
                merged = dict(prev_ds)
                merged.update(export_row)
                if prev_ds.get("detail_fetch_status") == "ok":
                    # Preserve detail-sourced rights classification until refreshed.
                    merged["license_category"] = prev_ds.get(
                        "license_category", export_row["license_category"]
                    )
                    merged["allow_public"] = prev_ds.get("allow_public", export_row["allow_public"])
                    for row in prev_resources_by_pid.get(pid, []):
                        curr_resources[str(row["rid"])] = row
                curr_datasets[pid] = merged

        queue = _order_refresh_queue(export_datasets, prev_datasets)
        if max_requests is not None:
            queue = queue[:max_requests]

        info_requests_made = 0
        info_succeeded = 0
        info_failed = 0
        superseded_history = dict(prior_superseded)

        def _flush_checkpoint() -> dict[str, Any]:
            nonlocal superseded_history
            diff = compute_snapshot_diff(
                prev_datasets=prev_datasets,
                curr_datasets=curr_datasets,
                prev_resources=prev_resources,
                curr_resources=curr_resources,
                is_initial_snapshot=is_initial_snapshot,
            )
            superseded_history = _merge_superseded_history(
                prior_superseded,
                diff["superseded"],
                detected_at=export_at,
            )
            detail_pending = sum(
                1 for d in curr_datasets.values() if d.get("detail_fetch_status") == "pending"
            )
            lag = (
                compute_local_lag(
                    manifest_path=local_manifest,
                    curr_resources=curr_resources,
                    superseded_history=superseded_history,
                    detail_pending_datasets=detail_pending,
                )
                if local_manifest is not None
                else None
            )
            return _persist_state(
                state_dir=state_dir,
                export_sha256=export_sha256,
                export_record_count=export_record_count,
                export_at=export_at,
                curr_datasets=curr_datasets,
                curr_resources=curr_resources,
                diff=diff,
                superseded_history=superseded_history,
                local_lag=lag,
                info_requests_made=info_requests_made,
                info_succeeded_this_run=info_succeeded,
                info_failed_this_run=info_failed,
                is_initial_snapshot=is_initial_snapshot,
            )

        try:
            for pid in queue:
                raw_info, fetch_error = _request_with_retry(
                    active_client,
                    INFO_ENDPOINT,
                    params={"id": pid},
                    limiter=limiter,
                    max_retries=max_retries,
                    backoff_base_seconds=backoff_base_seconds,
                    backoff_max_seconds=backoff_max_seconds,
                    sleep=sleep,
                )
                info_requests_made += 1
                fetched_at = _utc_now_iso()

                if raw_info is None:
                    info_failed += 1
                    curr_datasets[pid] = {
                        **curr_datasets[pid],
                        "detail_fetch_status": "error",
                        "detail_fetch_error": fetch_error or "unknown_error",
                        "detail_fetched_at": fetched_at,
                    }
                else:
                    payload, parse_error = _parse_dataset_info_payload(raw_info)
                    if payload is None:
                        info_failed += 1
                        curr_datasets[pid] = {
                            **curr_datasets[pid],
                            "detail_fetch_status": "error",
                            "detail_fetch_error": parse_error or "invalid_payload",
                            "detail_fetched_at": fetched_at,
                        }
                    else:
                        try:
                            ds_record, res_records = normalize_dataset_detail(
                                export_datasets[pid],
                                payload,
                                fetched_at=fetched_at,
                            )
                        except PiiLeakError:
                            info_failed += 1
                            curr_datasets[pid] = {
                                **curr_datasets[pid],
                                "detail_fetch_status": "error",
                                "detail_fetch_error": "pii_scan_failed",
                                "detail_fetched_at": fetched_at,
                            }
                        except (CatalogParseError, ValueError):
                            info_failed += 1
                            curr_datasets[pid] = {
                                **curr_datasets[pid],
                                "detail_fetch_status": "error",
                                "detail_fetch_error": "normalize_failed",
                                "detail_fetched_at": fetched_at,
                            }
                        else:
                            info_succeeded += 1
                            curr_datasets[pid] = ds_record
                            # Replace any prior resources belonging to this dataset.
                            for old_rid in [
                                r for r, row in curr_resources.items() if row.get("pid") == pid
                            ]:
                                del curr_resources[old_rid]
                            for row in res_records:
                                curr_resources[str(row["rid"])] = row

                if info_requests_made % checkpoint_every == 0:
                    _flush_checkpoint()
        except KeyboardInterrupt:
            print("Interrupted; flushing checkpoint to disk...", file=sys.stderr)
            _flush_checkpoint()
            raise

        return _flush_checkpoint()
    finally:
        if owns_client:
            active_client.close()
