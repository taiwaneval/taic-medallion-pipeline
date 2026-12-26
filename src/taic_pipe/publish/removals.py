"""Projection and fail-closed validation of ``removals_log.json`` (TAI-693).

Projects observable dataset/resource removals, ID replacements (``superseded``),
and license changes strictly from the validated public ``changes.parquet`` table,
without modifying TAI-690's ``telemetry.json`` schema.

Transient or persistent ``dataset.info`` HTTP errors (such as ``http_404`` or
``http_500``) are read from ``datasets.parquet`` into a separate
``detail_fetch_errors`` list so they are never conflated with catalog export
absences (``dataset_removed``). No removal cause is inferred.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import pyarrow.parquet as pq  # type: ignore[import-untyped]

from taic_pipe.gold.telemetry import (
    CHANGES_FILE,
    DATASETS_FILE,
    TELEMETRY_FILE,
    validate_telemetry_bundle,
)
from taic_pipe.pii import PiiLeakError, scan_public_record_for_pii

REMOVALS_LOG_FILE: Final[str] = "removals_log.json"
REMOVALS_SCHEMA_VERSION: Final[int] = 1
ANOMALY_REMOVED_DATASETS_THRESHOLD: Final[int] = 10
ANOMALY_REMOVED_TOKEN_RATIO_THRESHOLD: Final[float] = 0.01

TRACKED_CHANGE_EVENTS: Final[tuple[str, ...]] = (
    "dataset_removed",
    "resource_removed",
    "resource_superseded",
    "dataset_license_changed",
)

OBSERVATION_TYPE_BY_EVENT: Final[dict[str, str]] = {
    "dataset_removed": "export_list_absent",
    "resource_removed": "resource_list_absent",
    "resource_superseded": "resource_id_replaced",
    "dataset_license_changed": "license_changed",
}

ALLOWED_TOP_LEVEL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "as_of",
        "last_sync_at",
        "sources",
        "catalog_official_tokens_denominator",
        "anomaly_thresholds",
        "summary",
        "intervals",
        "detail_fetch_errors",
        "limitations",
    }
)

ALLOWED_EVENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "snapshot_from",
        "snapshot_to",
        "comparability",
        "event_type",
        "observation_type",
        "pid",
        "rid",
        "resource_key",
        "org_name",
        "changed_fields",
        "before_license_category",
        "after_license_category",
        "before_allow_public",
        "after_allow_public",
        "before_od_type",
        "after_od_type",
        "before_official_token_count",
        "after_official_token_count",
        "before_all_size",
        "superseded_by_rid",
        "is_tightening",
    }
)

ALLOWED_DETAIL_ERROR_KEYS: Final[frozenset[str]] = frozenset(
    {
        "observation_type",
        "pid",
        "org_name",
        "license_category",
        "allow_public",
        "detail_fetch_error",
        "detail_fetched_at",
    }
)

_FORBIDDEN_EVENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "description",
        "title",
        "name",
        "keywords",
        "notes",
        "note",
        "queue_error_msg",
        "content",
        "text",
        "raw",
    }
)

_DEFAULT_LIMITATIONS: Final[list[str]] = [
    (
        "Entries record observable catalog snapshot differences only "
        "(an identifier present in snapshot_from was absent from snapshot_to's public "
        "export list). No removal cause or policy intent is inferred."
    ),
    (
        "dataset.search.export absences (dataset_removed) and dataset.info HTTP errors "
        "(detail_fetch_errors, such as transient http_404 or http_500) are tracked separately "
        "and never mixed."
    ),
    (
        "official_token_count totals and shares report null when prior snapshots lacked token "
        "counts (for example 2026-10-11), rather than fabricating zero."
    ),
    (
        "Only allow-listed identifiers, organization names, license states, and numeric metrics "
        "are emitted. Descriptions, corpus text, and personal contact fields are excluded."
    ),
]


class RemovalsValidationError(ValueError):
    """Raised when ``removals_log.json`` fails schema, invariant, or PII validation."""


def _share(numerator: int | None, denominator: int) -> float | None:
    if numerator is None or denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _is_license_tightening(before_allow_public: Any, after_allow_public: Any) -> bool:
    return before_allow_public is True and after_allow_public is False


def _project_event(row: Mapping[str, Any]) -> dict[str, Any]:
    event_type = str(row["event_type"])
    entry: dict[str, Any] = {
        "snapshot_from": str(row["snapshot_from"]),
        "snapshot_to": str(row["snapshot_to"]),
        "comparability": str(row["comparability"]),
        "event_type": event_type,
        "observation_type": OBSERVATION_TYPE_BY_EVENT[event_type],
        "pid": str(row["pid"]),
        "rid": str(row["rid"]) if row.get("rid") is not None else None,
        "resource_key": (str(row["resource_key"]) if row.get("resource_key") is not None else None),
        "org_name": str(row["org_name"]) if row.get("org_name") is not None else None,
        "before_license_category": (
            str(row["before_license_category"])
            if row.get("before_license_category") is not None
            else None
        ),
        "after_license_category": (
            str(row["after_license_category"])
            if row.get("after_license_category") is not None
            else None
        ),
        "before_allow_public": (
            bool(row["before_allow_public"])
            if isinstance(row.get("before_allow_public"), bool)
            else None
        ),
        "after_allow_public": (
            bool(row["after_allow_public"])
            if isinstance(row.get("after_allow_public"), bool)
            else None
        ),
        "before_od_type": (
            str(row["before_od_type"]) if row.get("before_od_type") is not None else None
        ),
        "after_od_type": (
            str(row["after_od_type"]) if row.get("after_od_type") is not None else None
        ),
        "before_official_token_count": (
            int(row["before_official_token_count"])
            if row.get("before_official_token_count") is not None
            else None
        ),
        "after_official_token_count": (
            int(row["after_official_token_count"])
            if row.get("after_official_token_count") is not None
            else None
        ),
        "before_all_size": (
            int(row["before_all_size"]) if row.get("before_all_size") is not None else None
        ),
        "superseded_by_rid": (
            str(row["superseded_by_rid"]) if row.get("superseded_by_rid") is not None else None
        ),
    }
    if event_type == "dataset_license_changed":
        entry["changed_fields"] = (
            str(row["changed_fields"]) if row.get("changed_fields") is not None else None
        )
        entry["is_tightening"] = _is_license_tightening(
            entry["before_allow_public"],
            entry["after_allow_public"],
        )
    return entry


def _summarize_tokens(
    events: Sequence[Mapping[str, Any]],
    denominator: int,
) -> tuple[int | None, int, int, float | None]:
    with_tokens = 0
    missing_tokens = 0
    token_sum = 0
    for ev in events:
        tok = ev.get("before_official_token_count")
        if isinstance(tok, int) and not isinstance(tok, bool):
            with_tokens += 1
            token_sum += tok
        else:
            missing_tokens += 1
    if with_tokens == 0:
        return None, 0, missing_tokens, None
    return token_sum, with_tokens, missing_tokens, _share(token_sum, denominator)


def _summarize_all_size(events: Sequence[Mapping[str, Any]]) -> int | None:
    sizes = [
        int(ev["before_all_size"])
        for ev in events
        if isinstance(ev.get("before_all_size"), int)
        and not isinstance(ev.get("before_all_size"), bool)
    ]
    return sum(sizes) if sizes else None


def _group_by_org(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    tokens: dict[str, int | None] = {}
    sizes: dict[str, int | None] = {}
    for ev in events:
        org = str(ev["org_name"]) if ev.get("org_name") else "(unknown)"
        counts[org] += 1
        tok = ev.get("before_official_token_count")
        if isinstance(tok, int) and not isinstance(tok, bool):
            tokens[org] = (tokens.get(org) or 0) + tok
        else:
            tokens.setdefault(org, None)
        sz = ev.get("before_all_size")
        if isinstance(sz, int) and not isinstance(sz, bool):
            sizes[org] = (sizes.get(org) or 0) + sz
        else:
            sizes.setdefault(org, None)

    return [
        {
            "org_name": org,
            "count": counts[org],
            "official_token_count": tokens.get(org),
            "all_size_bytes": sizes.get(org),
        }
        for org in sorted(counts, key=lambda name: (-counts[name], name))
    ]


def _group_by_license(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    tokens: dict[str, int | None] = {}
    for ev in events:
        cat = (
            str(ev["before_license_category"]) if ev.get("before_license_category") else "(unknown)"
        )
        counts[cat] += 1
        tok = ev.get("before_official_token_count")
        if isinstance(tok, int) and not isinstance(tok, bool):
            tokens[cat] = (tokens.get(cat) or 0) + tok
        else:
            tokens.setdefault(cat, None)

    return [
        {
            "before_license_category": cat,
            "count": counts[cat],
            "official_token_count": tokens.get(cat),
        }
        for cat in sorted(counts, key=lambda name: (-counts[name], name))
    ]


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> bytes:
    serialized = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n").encode(
        "utf-8"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return serialized


def validate_removals_log(
    payload_or_path: Mapping[str, Any] | Path,
) -> dict[str, Any]:
    """Fail-closed validator for ``removals_log.json``."""
    payload: Any
    if isinstance(payload_or_path, Path):
        try:
            payload = json.loads(payload_or_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RemovalsValidationError(
                f"Unable to parse removals log JSON: {payload_or_path}"
            ) from exc
    else:
        payload = payload_or_path

    if not isinstance(payload, Mapping):
        raise RemovalsValidationError("removals_log.json must be a JSON object")

    actual_top_keys = set(payload.keys())
    unexpected_top = sorted(actual_top_keys - ALLOWED_TOP_LEVEL_KEYS)
    missing_top = sorted(ALLOWED_TOP_LEVEL_KEYS - actual_top_keys)
    if unexpected_top:
        raise RemovalsValidationError(f"Unexpected top-level keys: {unexpected_top}")
    if missing_top:
        raise RemovalsValidationError(f"Missing required top-level keys: {missing_top}")
    if payload.get("schema_version") != REMOVALS_SCHEMA_VERSION:
        raise RemovalsValidationError(
            f"Unsupported removals_log schema_version: {payload.get('schema_version')!r}"
        )

    intervals = payload.get("intervals")
    if not isinstance(intervals, list):
        raise RemovalsValidationError("'intervals' must be a list")

    totals: Counter[str] = Counter()
    for interval in intervals:
        if not isinstance(interval, Mapping):
            raise RemovalsValidationError("Each interval entry must be an object")
        counts = interval.get("counts")
        events_map = interval.get("events")
        if not isinstance(counts, Mapping) or not isinstance(events_map, Mapping):
            raise RemovalsValidationError("Interval missing 'counts' or 'events' mapping")

        tightening_count = 0
        for et in TRACKED_CHANGE_EVENTS:
            ev_list = events_map.get(et)
            if not isinstance(ev_list, list):
                raise RemovalsValidationError(f"Interval events.{et} must be a list")
            if counts.get(et) != len(ev_list):
                raise RemovalsValidationError(
                    f"Interval count mismatch for {et}: counts={counts.get(et)} vs {len(ev_list)}"
                )
            totals[et] += len(ev_list)
            for ev in ev_list:
                if not isinstance(ev, Mapping):
                    raise RemovalsValidationError(f"Event in {et} must be an object")
                ev_keys = set(ev.keys())
                forbidden = sorted(ev_keys & _FORBIDDEN_EVENT_KEYS)
                if forbidden:
                    raise RemovalsValidationError(f"Forbidden keys in {et} event: {forbidden}")
                extra = sorted(ev_keys - ALLOWED_EVENT_KEYS)
                if extra:
                    raise RemovalsValidationError(f"Non-allow-listed keys in {et} event: {extra}")
                if ev.get("event_type") != et:
                    raise RemovalsValidationError(
                        f"Event type mismatch: expected {et}, got {ev.get('event_type')!r}"
                    )
                expected_obs = OBSERVATION_TYPE_BY_EVENT[et]
                if ev.get("observation_type") != expected_obs:
                    raise RemovalsValidationError(
                        f"observation_type mismatch for {et}: expected {expected_obs}"
                    )
                if et == "dataset_license_changed":
                    expected_tight = _is_license_tightening(
                        ev.get("before_allow_public"),
                        ev.get("after_allow_public"),
                    )
                    if ev.get("is_tightening") is not expected_tight:
                        raise RemovalsValidationError(
                            f"is_tightening mismatch for pid={ev.get('pid')}"
                        )
                    if expected_tight:
                        tightening_count += 1

        if counts.get("license_tightening") != tightening_count:
            raise RemovalsValidationError("Interval license_tightening count mismatch")
        totals["license_tightening"] += tightening_count

    detail_errors = payload.get("detail_fetch_errors")
    if not isinstance(detail_errors, list):
        raise RemovalsValidationError("'detail_fetch_errors' must be a list")
    for err in detail_errors:
        if not isinstance(err, Mapping):
            raise RemovalsValidationError("Each detail_fetch_errors entry must be an object")
        err_keys = set(err.keys())
        extra = sorted(err_keys - ALLOWED_DETAIL_ERROR_KEYS)
        if extra:
            raise RemovalsValidationError(f"Non-allow-listed keys in detail_fetch_errors: {extra}")
        if err.get("observation_type") != "dataset_info_fetch_error":
            raise RemovalsValidationError(
                "detail_fetch_errors entries must have observation_type='dataset_info_fetch_error'"
            )

    summary = payload.get("summary")
    if not isinstance(summary, Mapping):
        raise RemovalsValidationError("'summary' must be an object")
    summary_counts = summary.get("counts")
    if not isinstance(summary_counts, Mapping):
        raise RemovalsValidationError("'summary.counts' must be an object")
    for key in (*TRACKED_CHANGE_EVENTS, "license_tightening"):
        if summary_counts.get(key) != totals[key]:
            raise RemovalsValidationError(
                f"Summary count mismatch for {key}: {summary_counts.get(key)} vs {totals[key]}"
            )
    if summary.get("detail_fetch_errors_count") != len(detail_errors):
        raise RemovalsValidationError("Summary detail_fetch_errors_count mismatch")

    scan_public_record_for_pii(payload)
    return {
        "valid": True,
        "as_of": payload["as_of"],
        "intervals_count": len(intervals),
        "summary_counts": {k: totals[k] for k in (*TRACKED_CHANGE_EVENTS, "license_tightening")},
        "detail_fetch_errors_count": len(detail_errors),
        "pii_scan": "passed",
    }


def build_removals_log(
    gold_dir: Path,
    *,
    output_path: Path | None = None,
    validate_gold: bool = True,
    removed_datasets_threshold: int = ANOMALY_REMOVED_DATASETS_THRESHOLD,
    removed_token_ratio_threshold: float = ANOMALY_REMOVED_TOKEN_RATIO_THRESHOLD,
) -> dict[str, Any]:
    """Build and validate ``removals_log.json`` strictly from public gold tables."""
    if validate_gold:
        validate_telemetry_bundle(gold_dir)

    tel_payload = json.loads((gold_dir / TELEMETRY_FILE).read_text(encoding="utf-8"))
    changes_rows = pq.read_table(gold_dir / CHANGES_FILE).to_pylist()
    datasets_rows = pq.read_table(gold_dir / DATASETS_FILE).to_pylist()

    catalog_tokens_denominator = sum(
        int(row["official_all_token_count"])
        for row in datasets_rows
        if row.get("official_all_token_count") is not None
    )

    detail_fetch_errors: list[dict[str, Any]] = []
    for row in sorted(datasets_rows, key=lambda r: str(r["pid"])):
        if row.get("detail_fetch_status") == "error":
            detail_fetch_errors.append(
                {
                    "observation_type": "dataset_info_fetch_error",
                    "pid": str(row["pid"]),
                    "org_name": str(row["org_name"]) if row.get("org_name") is not None else None,
                    "license_category": str(row["license_category"]),
                    "allow_public": bool(row["allow_public"]),
                    "detail_fetch_error": (
                        str(row["detail_fetch_error"])
                        if row.get("detail_fetch_error") is not None
                        else None
                    ),
                    "detail_fetched_at": (
                        str(row["detail_fetched_at"])
                        if row.get("detail_fetched_at") is not None
                        else None
                    ),
                }
            )

    grouped_intervals: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in changes_rows:
        key = (str(row["snapshot_from"]), str(row["snapshot_to"]))
        grouped_intervals.setdefault(key, []).append(row)

    intervals_out: list[dict[str, Any]] = []
    total_counts: Counter[str] = Counter()

    for snap_from, snap_to in sorted(grouped_intervals):
        rows = grouped_intervals[(snap_from, snap_to)]
        first = rows[0]
        events_by_type: dict[str, list[dict[str, Any]]] = {et: [] for et in TRACKED_CHANGE_EVENTS}
        for row in sorted(
            rows,
            key=lambda r: (str(r["event_type"]), str(r["pid"]), str(r.get("rid") or "")),
        ):
            et = str(row["event_type"])
            if et in events_by_type:
                events_by_type[et].append(_project_event(row))

        ds_removed = events_by_type["dataset_removed"]
        res_removed = events_by_type["resource_removed"]
        res_superseded = events_by_type["resource_superseded"]
        lic_changed = events_by_type["dataset_license_changed"]
        tightening_count = sum(1 for ev in lic_changed if ev.get("is_tightening") is True)

        ds_tok_sum, ds_tok_with, ds_tok_miss, ds_tok_share = _summarize_tokens(
            ds_removed, catalog_tokens_denominator
        )
        res_tok_sum, res_tok_with, res_tok_miss, res_tok_share = _summarize_tokens(
            res_removed, catalog_tokens_denominator
        )
        sup_tok_sum, sup_tok_with, sup_tok_miss, sup_tok_share = _summarize_tokens(
            res_superseded, catalog_tokens_denominator
        )

        counts = {
            "dataset_removed": len(ds_removed),
            "resource_removed": len(res_removed),
            "resource_superseded": len(res_superseded),
            "dataset_license_changed": len(lic_changed),
            "license_tightening": tightening_count,
        }
        for k, v in counts.items():
            total_counts[k] += v

        ds_removed_ge = len(ds_removed) >= removed_datasets_threshold
        token_share_gt = (
            ds_tok_share is not None and ds_tok_share > removed_token_ratio_threshold
        ) or (res_tok_share is not None and res_tok_share > removed_token_ratio_threshold)
        tightening_detected = tightening_count > 0

        intervals_out.append(
            {
                "snapshot_from": snap_from,
                "snapshot_to": snap_to,
                "snapshot_from_completeness": str(first["snapshot_from_completeness"]),
                "snapshot_to_completeness": str(first["snapshot_to_completeness"]),
                "comparability": str(first["comparability"]),
                "counts": counts,
                "removed_token_summary": {
                    "catalog_official_tokens_denominator": catalog_tokens_denominator,
                    "dataset_removed_official_token_count": ds_tok_sum,
                    "dataset_removed_records_with_tokens": ds_tok_with,
                    "dataset_removed_records_missing_tokens": ds_tok_miss,
                    "dataset_removed_official_token_share": ds_tok_share,
                    "dataset_removed_all_size_bytes_sum": _summarize_all_size(ds_removed),
                    "resource_removed_official_token_count": res_tok_sum,
                    "resource_removed_records_with_tokens": res_tok_with,
                    "resource_removed_records_missing_tokens": res_tok_miss,
                    "resource_removed_official_token_share": res_tok_share,
                    "resource_superseded_official_token_count": sup_tok_sum,
                    "resource_superseded_records_with_tokens": sup_tok_with,
                    "resource_superseded_records_missing_tokens": sup_tok_miss,
                    "resource_superseded_official_token_share": sup_tok_share,
                },
                "dataset_removed_by_org": _group_by_org(ds_removed),
                "dataset_removed_by_license": _group_by_license(ds_removed),
                "resource_removed_by_org": _group_by_org(res_removed),
                "resource_removed_by_license": _group_by_license(res_removed),
                "anomaly_flags": {
                    "dataset_removed_ge_threshold": ds_removed_ge,
                    "removed_token_share_gt_threshold": token_share_gt,
                    "license_tightening_detected": tightening_detected,
                    "any_triggered": ds_removed_ge or token_share_gt or tightening_detected,
                    "thresholds": {
                        "dataset_removed_count": removed_datasets_threshold,
                        "removed_token_ratio": removed_token_ratio_threshold,
                    },
                },
                "events": events_by_type,
            }
        )

    err_by_code = Counter(str(e["detail_fetch_error"] or "unknown") for e in detail_fetch_errors)
    latest_interval = (
        {
            "snapshot_from": intervals_out[-1]["snapshot_from"],
            "snapshot_to": intervals_out[-1]["snapshot_to"],
            "comparability": intervals_out[-1]["comparability"],
            "counts": dict(intervals_out[-1]["counts"]),
            "anomaly_flags": dict(intervals_out[-1]["anomaly_flags"]),
        }
        if intervals_out
        else None
    )

    artifacts = tel_payload.get("artifacts", {})
    payload: dict[str, Any] = {
        "schema_version": REMOVALS_SCHEMA_VERSION,
        "as_of": str(tel_payload["as_of"]),
        "last_sync_at": str(tel_payload["last_sync_at"]),
        "sources": {
            CHANGES_FILE: {
                "row_count": artifacts[CHANGES_FILE]["row_count"],
                "sha256": artifacts[CHANGES_FILE]["sha256"],
            },
            DATASETS_FILE: {
                "row_count": artifacts[DATASETS_FILE]["row_count"],
                "sha256": artifacts[DATASETS_FILE]["sha256"],
                "usage": "token_denominator_and_detail_fetch_errors_only",
            },
        },
        "catalog_official_tokens_denominator": catalog_tokens_denominator,
        "anomaly_thresholds": {
            "dataset_removed_count": removed_datasets_threshold,
            "removed_token_ratio": removed_token_ratio_threshold,
        },
        "summary": {
            "intervals_count": len(intervals_out),
            "counts": {
                et: total_counts.get(et, 0) for et in (*TRACKED_CHANGE_EVENTS, "license_tightening")
            },
            "latest_interval": latest_interval,
            "detail_fetch_errors_count": len(detail_fetch_errors),
            "detail_fetch_errors_by_code": dict(sorted(err_by_code.items())),
        },
        "intervals": intervals_out,
        "detail_fetch_errors": detail_fetch_errors,
        "limitations": list(_DEFAULT_LIMITATIONS),
    }

    try:
        validation = validate_removals_log(payload)
    except (RemovalsValidationError, PiiLeakError):
        raise

    if output_path is not None:
        _atomic_write_json(output_path, payload)

    return {"payload": payload, "validation": validation}
