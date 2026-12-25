"""Tests for simplified TAIC license classification (TAI-687)."""

from __future__ import annotations

import pytest

from taic_pipe.rights import (
    OGDL_LICENSE_ID,
    TAIC_SOVEREIGN_LICENSE_ID,
    DatasetRights,
    classify_license,
)


def test_output_contains_exact_two_fields() -> None:
    result = classify_license(
        license_name="政府資料開放授權條款-第1版",
        license_id=OGDL_LICENSE_ID,
        od_type="Y",
    )
    assert isinstance(result, DatasetRights)
    assert result.model_dump() == {
        "license_category": "ogdl-1.0",
        "allow_public": True,
    }
    assert set(result.model_dump()) == {"license_category", "allow_public"}


@pytest.mark.parametrize(
    ("license_name", "license_id", "od_type", "expected_category", "expected_public"),
    [
        # Standalone OGDL v1 (with and without version suffix)
        ("政府資料開放授權條款", OGDL_LICENSE_ID, "Y", "ogdl-1.0", True),
        ("政府資料開放授權條款-第1版", OGDL_LICENSE_ID, "Y", "ogdl-1.0", True),
        ("政府資料開放授權條款", None, "Y", "ogdl-1.0", True),
        ("政府資料開放授權條款-第1版", None, " y ", "ogdl-1.0", True),
        # OGDL requires od_type == "Y" to allow public release
        ("政府資料開放授權條款", OGDL_LICENSE_ID, "N", "ogdl-1.0", False),
        ("政府資料開放授權條款", OGDL_LICENSE_ID, None, "ogdl-1.0", False),
        ("政府資料開放授權條款", OGDL_LICENSE_ID, "yes", "ogdl-1.0", False),
        # Unknown OGDL version fails closed
        ("政府資料開放授權條款-第2版", None, "Y", "unknown", False),
        # Primary TAIC sovereign ID and 語料 vs 資料 two-character difference
        (
            "臺灣主權AI訓練語料授權條款-第1版",
            TAIC_SOVEREIGN_LICENSE_ID,
            "N",
            "taic-sovereign-only",
            False,
        ),
        ("臺灣主權AI訓練資料授權條款-第1版", None, "N", "taic-sovereign-only", False),
        ("台灣主權AI訓練資料授權條款", None, "Y", "taic-sovereign-only", False),
        ("臺灣主權AI訓練語料授權條款", None, "Y", "taic-sovereign-only", False),
        # Compound licenses with "+" and 訓練資料 vs 訓練語料 overlay
        (
            "CC授權-姓名標示+臺灣主權AI訓練資料授權條款-第1版",
            None,
            "N",
            "cc-other",
            False,
        ),
        (
            "CC授權-姓名標示 + 臺灣主權AI訓練語料授權條款-第1版",
            None,
            "N",
            "cc-other",
            False,
        ),
        (
            "CC授權-姓名標示-禁止改作+臺灣主權AI訓練資料授權條款-第1版",
            None,
            "N",
            "cc-nd",
            False,
        ),
        (
            "CC授權-姓名標示-非商業性-禁止改作+臺灣主權AI訓練資料授權條款-第1版",
            None,
            "N",
            "cc-nd",
            False,
        ),
        (
            "開放資料共享授權-開放資料庫+臺灣主權AI訓練資料授權條款-第1版",
            None,
            "N",
            "odc-odbl",
            False,
        ),
        (
            "開放資料共享授權-公眾領域貢獻+臺灣主權AI訓練資料授權條款-第1版",
            None,
            "N",
            "odc-other",
            False,
        ),
        # Reversed component order and full-width separators
        (
            "臺灣主權AI訓練資料授權條款－第1版＋CC授權-姓名標示",
            None,
            "N",
            "cc-other",
            False,
        ),
        # CC BY with od_type=N cross-case and other census licenses
        ("CC授權-姓名標示", "84e2d4c3-c528-4405-94c4-0a5b042d852a", "N", "cc-other", False),
        ("CC授權-姓名標示", None, "Y", "cc-other", False),
        (
            "CC授權-姓名標示-禁止改作",
            "e3f4a5b6-c7d8-9e0f-a1b2-c3d4e5f6a7b8",
            "N",
            "cc-nd",
            False,
        ),
        (
            "CC授權-姓名標示-非商業性-禁止改作",
            "90e9e493-135f-4a16-ab91-1f70a5f5c734",
            "N",
            "cc-nd",
            False,
        ),
        (
            "開放資料共享授權-開放資料庫",
            "c1e2f3a4-b5d6-7e8f-9a0b-c1d2e3f4a5b6",
            "N",
            "odc-odbl",
            False,
        ),
        (
            "開放資料共享授權-姓名標示",
            "a5eb7c67-69c9-42e7-a130-abe585c7d6e4",
            "N",
            "odc-other",
            False,
        ),
        # English CC variants
        ("CC-BY-4.0", None, "Y", "cc-other", False),
        ("CC-BY-ND-4.0", None, "N", "cc-nd", False),
        ("CC-BY-NC-ND-4.0", None, "N", "cc-nd", False),
        # Compound OGDL + TAIC overlay still keeps allow_public False (fail-closed)
        (
            "政府資料開放授權條款-第1版+臺灣主權AI訓練資料授權條款-第1版",
            None,
            "Y",
            "ogdl-1.0",
            False,
        ),
        # Fallback to known license_id when license_name is absent
        (None, OGDL_LICENSE_ID.upper(), "Y", "ogdl-1.0", True),
        ("", TAIC_SOVEREIGN_LICENSE_ID, "N", "taic-sovereign-only", False),
        # Unknown, malformed, or conflicting inputs fail closed
        (None, None, "Y", "unknown", False),
        ("", "", "Y", "unknown", False),
        ("某未知授權條款", None, "Y", "unknown", False),
        ("政府資料開放授權條款+", None, "Y", "unknown", False),
        ("政府資料開放授權條款+未知附加條款", None, "Y", "unknown", False),
        ("政府資料開放授權條款+CC授權-姓名標示", None, "Y", "unknown", False),
        # Known license_id disagrees with license_name -> fail closed
        ("政府資料開放授權條款", TAIC_SOVEREIGN_LICENSE_ID, "Y", "unknown", False),
        ("臺灣主權AI訓練語料授權條款-第1版", OGDL_LICENSE_ID, "Y", "unknown", False),
        # Unknown license_id falls back to valid license_name
        (
            "CC授權-姓名標示+臺灣主權AI訓練資料授權條款-第1版",
            "00000000-0000-0000-0000-000000000099",
            "N",
            "cc-other",
            False,
        ),
    ],
)
def test_classify_license(
    license_name: str | None,
    license_id: str | None,
    od_type: str | None,
    expected_category: str,
    expected_public: bool,
) -> None:
    result = classify_license(
        license_name=license_name,
        license_id=license_id,
        od_type=od_type,
    )
    assert result.license_category == expected_category
    assert result.allow_public is expected_public
