"""Tests for dual-layer PII allow-listing, redaction, and fail-closed scanning (TAI-687)."""

from __future__ import annotations

from typing import Any

import pytest

from taic_pipe.pii import (
    RESOURCE_ALLOWED_KEYS,
    TOP_LEVEL_ALLOWED_KEYS,
    PiiLeakError,
    redact_text,
    sanitize_dataset_info,
    scan_public_record_for_pii,
)


def _synthetic_detail() -> dict[str, Any]:
    return {
        "pid": "06026121-7dcd-4000-8000-000000000001",
        "title": "合成測試資料集",
        "description": (
            "聯絡信箱 contact@example.gov.tw，手機 0912-345-678，"
            "市話 (02)2345-6789#123，備用 04-22289111 分機 456，"
            "測試證號 A123456789，參考編號 06026121-7dcd-4000-8000-000000000002。"
        ),
        "org_name": "測試機關",
        "gov_type": "CENTRAL",
        "license_id": "84e91e83-6ac4-4d45-bf11-ad95bc1e0815",
        "license_name": "政府資料開放授權條款",
        "all_size": 1024,
        "all_token_count": 250,
        "created": "2026-01-01T00:00:00Z",
        "changed": "2026-01-02T00:00:00Z",
        "metadata_changed": "2026-01-03T00:00:00Z",
        "url": "https://example.gov.tw/dataset/06026121-7dcd-4000-8000-000000000001",
        # Forbidden top-level keys (synthetic only)
        "author": "測試承辦人",
        "author_email": "officer@example.gov.tw",
        "author_phone": "02-2345-0000",
        "maintainer": "測試維護者",
        "maintainer_email": "maint@example.gov.tw",
        "maintainer_phone": "0900-000-111",
        "notes": "內部審查備註：請洽 0900-000-222",
        "unexpected_top_field": "should-be-dropped",
        "extras": [
            {"key": "od_type", "value": "Y"},
            {"key": "license_effective_date", "value": "permanent"},
            {"key": "application_tag", "value": "環境資源"},
            {"key": "language_tag", "value": "zh-TW"},
            {"key": "author_backup", "value": "should-be-dropped"},
            {"key": "notes", "value": "should-be-dropped"},
        ],
        "resources": [
            {
                "rid": "1234560123456789abcdef0123456789abcd",
                "name": "合成 CSV",
                "file_format": "CSV",
                "size": 512,
                "hash": "0212345678abcdef0123456789abcdef01234567",
                "json_path": "resources_json_revision/123/456/0123456789abcdef0123456789abcd.json",
                "json_size": "256",
                "token_count": 120,
                "queue_status": "done",
                "queue_retry_count": "0",
                # Forbidden resource-level keys
                "queue_error_msg": "PHP Warning contact admin@example.gov.tw 02-2345-9999",
                "author": "資源承辦人",
                "maintainer_email": "res-maint@example.gov.tw",
                "notes": "內部錯誤訊息",
                "extra_resource_field": "dropped",
            }
        ],
    }


def test_allow_lists_exclude_forbidden_keys() -> None:
    for key_set in (TOP_LEVEL_ALLOWED_KEYS, RESOURCE_ALLOWED_KEYS):
        for key in key_set:
            lowered = key.lower()
            assert not lowered.startswith("author")
            assert not lowered.startswith("maintainer")
            assert not lowered.startswith("contact")
            assert lowered not in {"notes", "note", "queue_error_msg", "email", "phone", "tel"}


def test_sanitize_dataset_info_filters_both_layers_and_redacts_description() -> None:
    sanitized = sanitize_dataset_info(_synthetic_detail())

    assert sanitized["pid"] == "06026121-7dcd-4000-8000-000000000001"
    assert sanitized["od_type"] == "Y"
    assert sanitized["license_effective_date"] == "permanent"
    assert sanitized["application_tag"] == "環境資源"
    assert sanitized["language_tag"] == "zh-TW"

    # Forbidden and unallow-listed top-level fields must be absent
    for forbidden in (
        "author",
        "author_email",
        "author_phone",
        "maintainer",
        "maintainer_email",
        "maintainer_phone",
        "notes",
        "unexpected_top_field",
        "author_backup",
        "extras",
    ):
        assert forbidden not in sanitized

    description = sanitized["description"]
    assert "[REDACTED_EMAIL]" in description
    assert description.count("[REDACTED_PHONE]") == 3
    assert "[REDACTED_ID]" in description
    assert "contact@example.gov.tw" not in description
    assert "0912-345-678" not in description
    assert "(02)2345-6789" not in description
    assert "04-22289111" not in description
    assert "A123456789" not in description
    # UUIDs and hashes must be preserved intact
    assert "06026121-7dcd-4000-8000-000000000002" in description

    assert len(sanitized["resources"]) == 1
    resource = sanitized["resources"][0]
    assert resource["rid"] == "1234560123456789abcdef0123456789abcd"
    assert resource["hash"] == "0212345678abcdef0123456789abcdef01234567"
    assert resource["queue_status"] == "done"
    for forbidden in (
        "queue_error_msg",
        "author",
        "maintainer_email",
        "notes",
        "extra_resource_field",
    ):
        assert forbidden not in resource

    # Output itself passes the fail-closed scanner
    scan_public_record_for_pii(sanitized)


def test_sanitize_dataset_info_supports_dict_extras() -> None:
    detail = _synthetic_detail()
    detail["extras"] = {"od_type": "N", "textual_tag": "法規", "maintainer_note": "secret"}
    sanitized = sanitize_dataset_info(detail)
    assert sanitized["od_type"] == "N"
    assert sanitized["textual_tag"] == "法規"
    assert "maintainer_note" not in sanitized


def test_sanitize_dataset_info_handles_none_resources_and_rejects_bad_shape() -> None:
    detail = _synthetic_detail()
    detail["resources"] = None
    assert sanitize_dataset_info(detail)["resources"] == []

    bad = _synthetic_detail()
    bad["resources"] = ["not-a-dict"]
    with pytest.raises(ValueError):
        sanitize_dataset_info(bad)


def test_sanitize_dataset_info_fails_closed_if_pii_in_unredacted_allowed_field() -> None:
    detail = _synthetic_detail()
    detail["url"] = "https://example.gov.tw/contact?email=leak@example.gov.tw"
    with pytest.raises(PiiLeakError) as exc_info:
        sanitize_dataset_info(detail)
    assert "leak@example.gov.tw" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("寫信給 test.user+1@example.gov.tw。", "寫信給 [REDACTED_EMAIL]。"),
        ("手機 0912345678 或 0912-345-678", "手機 [REDACTED_PHONE] 或 [REDACTED_PHONE]"),
        ("國際碼 +886-912-345-678", "國際碼 [REDACTED_PHONE]"),
        ("市話 (02)27049805-19", "市話 [REDACTED_PHONE]"),
        ("市話 04-22289111#65216", "市話 [REDACTED_PHONE]"),
        ("市話 02-2345-6789 ext. 123", "市話 [REDACTED_PHONE]"),
        ("市話 06-221-7201", "市話 [REDACTED_PHONE]"),
        ("馬祖 0836-22123", "馬祖 [REDACTED_PHONE]"),
        ("免付費 0800-123-456", "免付費 [REDACTED_PHONE]"),
        ("身分證 A123456789 與居留證 b800000001", "身分證 [REDACTED_ID] 與居留證 [REDACTED_ID]"),
        ("日期 2026-12-25 與位元組 1048576000", "日期 2026-12-25 與位元組 1048576000"),
        (
            "UUID 06026121-7dcd-4b00-8a11-123456789012 與 SHA1 "
            "0212345678abcdef0123456789abcdef01234567",
            "UUID 06026121-7dcd-4b00-8a11-123456789012 與 SHA1 "
            "0212345678abcdef0123456789abcdef01234567",
        ),
    ],
)
def test_redact_text_is_deterministic_and_idempotent(raw: str, expected: str) -> None:
    once = redact_text(raw)
    twice = redact_text(once)
    assert once == expected
    assert twice == expected


@pytest.mark.parametrize(
    ("payload", "secret_value"),
    [
        ("聯絡方式 officer@example.gov.tw", "officer@example.gov.tw"),
        ("手機 0912-345-678", "0912-345-678"),
        ("市話 (02)2345-6789#12", "2345-6789"),
        ("市話 0277407806", "0277407806"),
        ("證號 B234567890", "B234567890"),
        ({"author": "測試人員"}, "測試人員"),
        ({"resources": [{"queue_error_msg": "boom"}]}, "boom"),
        ({"nested": [{"maintainer_phone": "none"}]}, "maintainer_phone"),
        ({"notes": "internal"}, "internal"),
        ({"officer@example.gov.tw": "ok"}, "officer@example.gov.tw"),
    ],
)
def test_scan_public_record_for_pii_fails_closed_without_echoing_value(
    payload: Any, secret_value: str
) -> None:
    with pytest.raises(PiiLeakError) as exc_info:
        scan_public_record_for_pii(payload)
    assert exc_info.value.findings
    # Never echo raw PII values in exception text (keys are structural, so only
    # check non-key secret strings).
    if secret_value not in {"maintainer_phone"}:
        assert secret_value not in str(exc_info.value)


def test_scan_public_record_allows_clean_redacted_metadata() -> None:
    clean = {
        "pid": "06026121-7dcd-4b00-8a11-123456789012",
        "description": "聯絡 [REDACTED_EMAIL] / [REDACTED_PHONE] / [REDACTED_ID]",
        "all_size": 1048576000,
        "updated_at": "2026-12-25",
        "resources": [
            {
                "rid": "1234560123456789abcdef0123456789abcd",
                "hash": "0212345678abcdef0123456789abcdef01234567",
                "token_count": 50000,
            }
        ],
    }
    scan_public_record_for_pii(clean)


@pytest.mark.parametrize(
    ("rid", "json_path"),
    [
        (
            "abc12302-1234-4567-89ab-cdef01234567",
            "resources_json_revision/abc/123/02-1234-4567-89ab-cdef01234567.json",
        ),
        (
            "fedcba09-8765-4321-0123-456789abcdef",
            "resources_json_revision/fed/cba/09-8765-4321-0123-456789abcdef.json",
        ),
        (
            "01234504-2228-9111-1234-567890123456",
            "resources_json_revision/012/345/04-2228-9111-1234-567890123456.json",
        ),
    ],
)
def test_truncated_uuid_suffix_in_json_path_and_resource_key_is_preserved(
    rid: str, json_path: str
) -> None:
    resource_key = rid[6:]
    detail = _synthetic_detail()
    detail["resources"] = [
        {
            "rid": rid,
            "name": "合成資源",
            "file_format": "JSON",
            "size": 512,
            "hash": "0212345678abcdef0123456789abcdef01234567",
            "json_path": json_path,
            "json_size": 256,
            "token_count": 100,
            "queue_status": "done",
            "queue_retry_count": 0,
        }
    ]

    sanitized = sanitize_dataset_info(detail)
    assert sanitized["resources"][0]["json_path"] == json_path
    assert redact_text(resource_key) == resource_key
    scan_public_record_for_pii({"resource_key": resource_key, "json_path": json_path})


@pytest.mark.parametrize(
    "text",
    [
        "02-1234-5678-1234",
        "0912-3456-7890-1234-567890123456",
        "02-1234-4567-89ab-cdef01234567-0912-345-678",
        "resources_json_revision/abc/123/02-1234-4567-89ab-cdef01234567.json 0912-345-678",
        "prefix02-1234-4567-89ab-cdef01234567",
        "https://example.gov.tw/dataset?phone=02-2345-6789",
    ],
)
def test_non_truncated_uuid_phone_shapes_still_fail_closed(text: str) -> None:
    with pytest.raises(PiiLeakError):
        scan_public_record_for_pii(text)


def test_redact_text_preserves_truncated_uuid_but_redacts_adjacent_phone() -> None:
    raw = "檔案 02-1234-4567-89ab-cdef01234567.json 請洽 0912-345-678"
    assert redact_text(raw) == "檔案 02-1234-4567-89ab-cdef01234567.json 請洽 [REDACTED_PHONE]"
