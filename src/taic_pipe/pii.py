"""Dual-layer PII allow-listing, redaction, and fail-closed scanning (TAI-687).

TAIC's public ``dataset.info`` response carries personal contact data (such as
``author*``, ``maintainer*``, and ``notes``) and free-text fields that may
contain emails, phone numbers, or ID numbers. This module keeps public outputs
clean via three independent layers:
1. Explicit allow-lists for top-level fields, ``extras``, and ``resources[]``.
2. Deterministic regex redaction for free-text fields (including ``description``).
3. Fail-closed ``scan_public_record_for_pii()`` that raises ``PiiLeakError``
   without echoing any matched PII value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final

REDACTED_EMAIL: Final[str] = "[REDACTED_EMAIL]"
REDACTED_PHONE: Final[str] = "[REDACTED_PHONE]"
REDACTED_ID: Final[str] = "[REDACTED_ID]"

EXTRAS_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "license_effective_date",
        "od_type",
        "application_tag",
        "language_tag",
        "textual_tag",
        "release_year_start",
        "release_year_end",
    }
)

TOP_LEVEL_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "pid",
        "title",
        "description",
        "org_name",
        "gov_type",
        "license_id",
        "license_name",
        "license_effective_date",
        "od_type",
        "application_tag",
        "language_tag",
        "textual_tag",
        "release_year_start",
        "release_year_end",
        "coverage_temporal_start",
        "coverage_temporal_end",
        "coverage_spatial",
        "all_size",
        "all_token_count",
        "created",
        "changed",
        "metadata_changed",
        "url",
    }
)

RESOURCE_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "rid",
        "id",
        "name",
        "description",
        "file_format",
        "format",
        "size",
        "hash",
        "json_path",
        "json_size",
        "token_count",
        "queue_status",
        "queue_retry_count",
        "created",
        "changed",
        "metadata_changed",
        "last_modified",
        "url",
    }
)

_TOP_LEVEL_REDACT_KEYS: Final[frozenset[str]] = frozenset({"title", "description"})
_RESOURCE_REDACT_KEYS: Final[frozenset[str]] = frozenset({"name", "description"})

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

# UUIDs, TAIC's truncated `2-4-4-4-12` UUID suffix (`rid[6:]` / `json_path` stem),
# and 30–64 char hex digests (SHA-1, SHA-256) are masked out before phone/ID
# matching so digit segments inside identifiers are never corrupted or flagged.
_UUID_PATTERN: Final = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    re.IGNORECASE,
)
_TRUNCATED_UUID_SUFFIX_PATTERN: Final = re.compile(
    r"(?<![A-Za-z0-9-])[0-9a-f]{2}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"(?![A-Za-z0-9-])",
    re.IGNORECASE,
)
_HEX_DIGEST_PATTERN: Final = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{30,64}(?![0-9a-fA-F])")

_EMAIL_PATTERN: Final = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_TW_MOBILE_PATTERN: Final = re.compile(
    r"(?<!\d)(?:(?:\(\+?886\)|\+?886)[-\s]?0?|0)9"
    r"(?:\d{2}[-\s]?\d{3}[-\s]?\d{3}|[-\s]\d{4}[-\s]\d{4})(?!\d)"
)
_TW_LANDLINE_EXT: Final = r"(?:\s*(?:#|分機|轉|ext\.?)\s*\d{1,6}|-\d{1,6})?"
_TW_LANDLINE_PATTERN: Final = re.compile(
    r"(?<!\d)(?:(?:\(\+?886\)|\+?886)[-\s]?)?"
    r"(?:"
    r"\(?08[23]6\)?[-\s]?\d{5}"
    r"|\(?080[09]\)?[-\s]?\d{3}[-\s]?\d{3}"
    r"|\(?0\d{1,3}\)?[-\s]?(?:\d{6,8}|\d{3,4}[-\s]\d{3,4})"
    r")" + _TW_LANDLINE_EXT + r"(?!\d)",
    re.IGNORECASE,
)
# Taiwan National ID (1/2) and new-format ARC resident certificate (8/9).
_TW_ID_PATTERN: Final = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][1289]\d{8}(?![A-Za-z0-9])")


class PiiLeakError(ValueError):
    """Raised when a candidate public record contains forbidden keys or PII patterns."""

    def __init__(self, findings: list[str] | tuple[str, ...]) -> None:
        self.findings: tuple[str, ...] = tuple(findings)
        summary = ", ".join(self.findings)
        super().__init__(f"PII scan failed closed ({len(self.findings)} finding(s)): {summary}")


def _is_forbidden_key(key: str) -> bool:
    lowered = key.strip().lower()
    return lowered in _FORBIDDEN_KEY_EXACT or lowered.startswith(_FORBIDDEN_KEY_PREFIXES)


def _mask_protected_tokens(text: str) -> tuple[str, list[tuple[str, str]]]:
    prefix = "\x00TAIC_KEEP_"
    while prefix in text:
        prefix = f"_{prefix}"

    saved: list[tuple[str, str]] = []

    def _stash(match: re.Match[str]) -> str:
        token = f"{prefix}{len(saved)}\x00"
        saved.append((token, match.group(0)))
        return token

    masked = _UUID_PATTERN.sub(_stash, text)
    masked = _TRUNCATED_UUID_SUFFIX_PATTERN.sub(_stash, masked)
    masked = _HEX_DIGEST_PATTERN.sub(_stash, masked)
    return masked, saved


def _restore_protected_tokens(text: str, saved: list[tuple[str, str]]) -> str:
    restored = text
    for token, original in saved:
        restored = restored.replace(token, original)
    return restored


def redact_text(text: str) -> str:
    """Deterministically redact emails, Taiwan phones, and ID numbers in free text.

    UUIDs and 30–64 char hexadecimal digests are preserved intact.
    """
    masked, saved = _mask_protected_tokens(text)
    masked = _EMAIL_PATTERN.sub(REDACTED_EMAIL, masked)
    masked = _TW_MOBILE_PATTERN.sub(REDACTED_PHONE, masked)
    masked = _TW_LANDLINE_PATTERN.sub(REDACTED_PHONE, masked)
    masked = _TW_ID_PATTERN.sub(REDACTED_ID, masked)
    return _restore_protected_tokens(masked, saved)


def _extract_allowed_extras(extras_raw: Any) -> dict[str, Any]:
    if extras_raw is None:
        return {}
    items: Mapping[str, Any]
    if isinstance(extras_raw, Mapping):
        items = extras_raw
    elif isinstance(extras_raw, list):
        parsed: dict[str, Any] = {}
        for entry in extras_raw:
            if not isinstance(entry, Mapping):
                continue
            key = entry.get("key")
            if isinstance(key, str):
                parsed[key] = entry.get("value")
        items = parsed
    else:
        raise ValueError(f"Unsupported extras container type: {type(extras_raw).__name__}")

    return {key: value for key, value in items.items() if key in EXTRAS_ALLOWED_KEYS}


def _find_text_pii_kinds(text: str) -> list[str]:
    masked, _ = _mask_protected_tokens(text)
    kinds: list[str] = []
    if _EMAIL_PATTERN.search(masked):
        kinds.append("email")
    if _TW_MOBILE_PATTERN.search(masked) or _TW_LANDLINE_PATTERN.search(masked):
        kinds.append("phone")
    if _TW_ID_PATTERN.search(masked):
        kinds.append("taiwan_id")
    return kinds


def _scan_text_findings(text: str, path: str, findings: list[str]) -> None:
    for kind in _find_text_pii_kinds(text):
        findings.append(f"{path}:{kind}")


def _walk_for_pii(node: Any, path: str, findings: list[str]) -> None:
    if isinstance(node, Mapping):
        for index, (raw_key, value) in enumerate(node.items()):
            key = str(raw_key)
            key_pii_kinds = _find_text_pii_kinds(key)
            safe_key = f"<redacted_key_{index}>" if key_pii_kinds else key
            child_path = f"{path}.{safe_key}"
            if _is_forbidden_key(key):
                findings.append(f"{child_path}:forbidden_key")
            for kind in key_pii_kinds:
                findings.append(f"{child_path}[key]:{kind}")
            _walk_for_pii(value, child_path, findings)
    elif isinstance(node, (list, tuple)):
        for index, item in enumerate(node):
            _walk_for_pii(item, f"{path}[{index}]", findings)
    elif isinstance(node, str):
        _scan_text_findings(node, path, findings)


def scan_public_record_for_pii(record: Any) -> None:
    """Fail-closed scanner for candidate public records and free-text strings.

    Raises ``PiiLeakError`` if any forbidden key or unredacted email, Taiwan
    phone number, or Taiwan ID/ARC pattern is found. Matched PII values are
    never echoed in the exception.
    """
    findings: list[str] = []
    _walk_for_pii(record, "$", findings)
    if findings:
        raise PiiLeakError(findings)


def _sanitize_resource(resource: Any) -> dict[str, Any]:
    if not isinstance(resource, Mapping):
        raise ValueError(f"Expected mapping in resources[], got {type(resource).__name__}")
    sanitized: dict[str, Any] = {}
    for key in sorted(RESOURCE_ALLOWED_KEYS):
        if key not in resource:
            continue
        value = resource[key]
        if key in _RESOURCE_REDACT_KEYS and isinstance(value, str):
            value = redact_text(value)
        sanitized[key] = value
    return sanitized


def sanitize_dataset_info(detail: Mapping[str, Any]) -> dict[str, Any]:
    """Project a raw ``dataset.info`` mapping through dual-layer allow-lists and redaction.

    Forbidden fields (including ``author*``, ``maintainer*``, ``notes``, and
    raw ``queue_error_msg``) are never copied. Free-text ``description`` and
    ``title`` fields (plus resource ``name``/``description``) are redacted
    deterministically, and the result is verified with
    ``scan_public_record_for_pii()`` before returning.
    """
    allowed_extras = _extract_allowed_extras(detail.get("extras"))
    sanitized: dict[str, Any] = {}

    for key in sorted(TOP_LEVEL_ALLOWED_KEYS):
        if key in detail and detail[key] is not None:
            value = detail[key]
        elif key in allowed_extras:
            value = allowed_extras[key]
        elif key in detail:
            value = detail[key]
        else:
            continue

        if key in _TOP_LEVEL_REDACT_KEYS and isinstance(value, str):
            value = redact_text(value)
        sanitized[key] = value

    resources_raw = detail.get("resources")
    if resources_raw is None:
        sanitized["resources"] = []
    elif isinstance(resources_raw, list):
        sanitized["resources"] = [_sanitize_resource(item) for item in resources_raw]
    else:
        raise ValueError(f"Expected list or None for resources, got {type(resources_raw).__name__}")

    scan_public_record_for_pii(sanitized)
    return sanitized
