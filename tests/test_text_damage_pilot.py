from __future__ import annotations

from typing import Any

import pytest

from analysis import text_damage_pilot as tdp

TEXT = (
    "本會為提升業務效能，依據相關法規辦理年度計畫，並請各單位於期限內完成資料彙整與查核作業。"
    "經檢討後，已就人員配置、經費運用及設備管理提出改善建議，後續將持續追蹤辦理情形。"
) * 4


def test_variants_are_deterministic_and_distinct() -> None:
    first = tdp.make_variants(TEXT[:300], "doc")
    assert first is not None and first == tdp.make_variants(TEXT[:300], "doc")
    assert set(first) == {"original", *tdp.DAMAGE}
    changed = sum(a != b for a, b in zip(first["original"], first["confusable"], strict=True))
    assert 7 <= changed <= 9
    assert len(first["garble"]) == 300
    assert len(first["fracture"]) == 295 and first["fracture"].count("\n") == 5
    assert len(first["repeat"]) == 312


def test_unusable_text_is_skipped() -> None:
    assert tdp.make_variants("1234567890 " * 27, "doc") is None


def test_every_confusable_changes_the_character() -> None:
    assert all(a != b for a, b in tdp.CONFUSABLE.items())


def _rows(damaged: dict[str, float]) -> list[dict[str, Any]]:
    return [
        dict(
            org=org,
            passage=f"{org}-{i}",
            kind=kind,
            score=0.01 * i if kind == "original" else damaged[org],
        )
        for org in damaged
        for i in range(10)
        for kind in ("original", *tdp.DAMAGE)
    ]


def test_summary_applies_gates_per_agency() -> None:
    good = tdp.summarize(_rows({"a": 0.9, "b": 0.9}))
    assert good["passed"]
    # The cutoff allows one of the ten other-agency originals above it.
    assert good["agencies"]["a"]["cutoff"] == pytest.approx(0.08)
    assert good["agencies"]["a"]["flagged_originals"] == pytest.approx(0.1)

    bad = tdp.summarize(_rows({"a": 0.9, "b": 0.05}))
    assert not bad["passed"] and not bad["checks"]["gap"]
    assert bad["agencies"]["b"]["sensitivity"] == 0
    assert bad["agencies"]["b"]["paired_win"] == pytest.approx(0.5)
