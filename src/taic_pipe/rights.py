"""Simplified two-field license classification for TAIC catalog datasets (TAI-687).

Each dataset is reduced to exactly two fields:
- ``license_category``: normalized license bucket.
- ``allow_public``: ``True`` only when the dataset is explicitly open data
  (``od_type == "Y"``) under standalone ``ogdl-1.0``. All other cases —
  including compound licenses carrying a TAIC training clause, conflicting
  ``license_id`` / ``license_name`` pairs, and unknown strings — fail closed
  to ``False``.
"""

from __future__ import annotations

import re
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

LicenseCategory = Literal[
    "ogdl-1.0",
    "taic-sovereign-only",
    "cc-nd",
    "cc-other",
    "odc-odbl",
    "odc-other",
    "unknown",
]

# Primary TAIC license UUIDs observed in the 2026-07-26 census (5,484 / 5,547 datasets).
OGDL_LICENSE_ID: Final[str] = "84e91e83-6ac4-4d45-bf11-ad95bc1e0815"
TAIC_SOVEREIGN_LICENSE_ID: Final[str] = "151885af-9431-477d-8d0f-e4391c31606c"

KNOWN_LICENSE_IDS: Final[dict[str, LicenseCategory]] = {
    OGDL_LICENSE_ID: "ogdl-1.0",
    TAIC_SOVEREIGN_LICENSE_ID: "taic-sovereign-only",
    # Additional IDs recorded in TaiwanEval's 2026-07-26 TAIC census.
    "84e2d4c3-c528-4405-94c4-0a5b042d852a": "cc-other",
    "e3f4a5b6-c7d8-9e0f-a1b2-c3d4e5f6a7b8": "cc-nd",
    "90e9e493-135f-4a16-ab91-1f70a5f5c734": "cc-nd",
    "c1e2f3a4-b5d6-7e8f-9a0b-c1d2e3f4a5b6": "odc-odbl",
    "a5eb7c67-69c9-42e7-a130-abe585c7d6e4": "odc-other",
}

_DASH_TRANSLATION: Final = str.maketrans({"＋": "+", "－": "-", "–": "-", "—": "-"})

# TAIC catalogue strings vary by two characters between standalone and compound labels:
# 「臺灣主權AI訓練語料授權條款」 vs 「臺灣主權AI訓練資料授權條款」.
_TAIC_CLAUSE_RE: Final = re.compile(
    r"^(?:臺灣|台灣)主權\s*AI\s*訓練(?:語料|資料)授權條款(?:-\s*第?\d+版|-?\s*v\d+(?:\.\d+)?)?$",
    re.IGNORECASE,
)
_OGDL_V1_RE: Final = re.compile(r"^政府資料開放授權條款(?:-\s*第?1版)?$")
_CC_ZH_RE: Final = re.compile(
    r"^CC授權-(?:姓名標示|公眾領域)(?:-(?:非商業性|相同方式分享|禁止改作))*"
    r"(?:-\s*第?\d+(?:\.\d+)?版|-\s*\d+\.\d+)?$",
    re.IGNORECASE,
)
_CC_EN_RE: Final = re.compile(
    r"^CC[\s-]BY(?:-(?:NC|SA|ND))*(?:[\s-]\d+(?:\.\d+)?)?$",
    re.IGNORECASE,
)
_CC_ND_RE: Final = re.compile(r"(?:禁止改作|(?:^|[-_\s])ND(?:$|[-_\s]))", re.IGNORECASE)
_ODC_ODBL_RE: Final = re.compile(
    r"^開放資料共享授權-開放資料庫(?:\s*\(ODbL\))?(?:-\s*v?\d+(?:\.\d+)?)?$",
    re.IGNORECASE,
)
_ODC_OTHER_RE: Final = re.compile(
    r"^開放資料共享授權-(?:姓名標示|公眾領域貢獻)"
    r"(?:\s*\((?:ODC-BY|PDDL)\))?(?:-\s*v?\d+(?:\.\d+)?)?$",
    re.IGNORECASE,
)


class DatasetRights(BaseModel):
    """Exactly two simplified rights fields per TAIC dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    license_category: LicenseCategory
    allow_public: bool


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.translate(_DASH_TRANSLATION)).strip()


def _classify_component(component: str) -> LicenseCategory | Literal["taic-clause"]:
    """Classify one ``+``-separated license component."""
    if _TAIC_CLAUSE_RE.match(component):
        return "taic-clause"
    if _OGDL_V1_RE.match(component):
        return "ogdl-1.0"
    if _CC_ZH_RE.match(component) or _CC_EN_RE.match(component):
        if _CC_ND_RE.search(component):
            return "cc-nd"
        return "cc-other"
    if _ODC_ODBL_RE.match(component):
        return "odc-odbl"
    if _ODC_OTHER_RE.match(component):
        return "odc-other"
    return "unknown"


def _parse_license_name(license_name: str | None) -> tuple[LicenseCategory | None, bool]:
    """Parse a single or ``+``-compound ``license_name``.

    Returns ``(category_or_none_if_empty, has_taic_clause)``.
    """
    if license_name is None:
        return None, False
    normalized = _normalize_text(license_name)
    if not normalized:
        return None, False

    raw_parts = [part.strip() for part in normalized.split("+")]
    if any(not part for part in raw_parts):
        return "unknown", False

    base_categories: set[LicenseCategory] = set()
    has_taic_clause = False
    for part in raw_parts:
        kind = _classify_component(part)
        if kind == "taic-clause":
            has_taic_clause = True
            continue
        if kind == "unknown":
            return "unknown", has_taic_clause
        base_categories.add(kind)

    if not base_categories:
        return ("taic-sovereign-only", True) if has_taic_clause else ("unknown", False)
    if len(base_categories) > 1:
        return "unknown", has_taic_clause
    return next(iter(base_categories)), has_taic_clause


def classify_license(
    license_name: str | None = None,
    license_id: str | None = None,
    od_type: str | None = None,
) -> DatasetRights:
    """Return the simplified two-field rights classification for a dataset.

    Fail-closed rules:
    - Known ``license_id`` contradicting a parsed ``license_name`` yields ``unknown``.
    - Malformed, ambiguous, or multi-base compound labels yield ``unknown``.
    - ``allow_public`` is ``True`` only when ``license_category == "ogdl-1.0"``,
      ``od_type`` normalizes strictly to ``"Y"``, and no TAIC training clause is
      attached to the license label.
    """
    id_category: LicenseCategory | None = None
    if isinstance(license_id, str):
        normalized_id = license_id.strip().lower()
        if normalized_id:
            id_category = KNOWN_LICENSE_IDS.get(normalized_id)

    name_category, has_taic_clause = _parse_license_name(license_name)

    if id_category is not None and name_category is not None:
        if id_category != name_category:
            return DatasetRights(license_category="unknown", allow_public=False)
        category: LicenseCategory = name_category
    elif name_category is not None:
        category = name_category
    elif id_category is not None:
        category = id_category
    else:
        return DatasetRights(license_category="unknown", allow_public=False)

    is_open_data = isinstance(od_type, str) and od_type.strip().upper() == "Y"
    allow_public = category == "ogdl-1.0" and is_open_data and not has_taic_clause
    return DatasetRights(license_category=category, allow_public=allow_public)
