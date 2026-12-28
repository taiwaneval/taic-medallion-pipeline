from __future__ import annotations

from typing import Any

import pytest

from analysis import text_damage_audit as tda
from analysis.content_audit import WEIGHTS_SHA, ContentAuditError
from analysis.text_damage_pilot import OPTIONS

CLEAN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
TYPO = [0.0, 0.9, 0.0, 0.0, 0.1, 0.0, 0.0]
TABLE = [0.0, 0.1, 0.0, 0.0, 0.9, 0.0, 0.0]


def _row(org: str, passage: str, kind: str, score: float, types: list[float]) -> dict[str, Any]:
    return dict(org=org, passage=passage, kind=kind, score=score, types=types, rules=[])


def test_rules_only_match_impossible_characters() -> None:
    assert tda.rule_hits("環境\ufffd保護") == ["replacement_character"]
    assert tda.rule_hits("環境\ue123保護") == ["private_use_inside_chinese"]
    assert tda.rule_hits("環境\x02保護") == ["control_character"]
    # Icon bullets, tabs, page breaks and newlines are not proof of damage.
    assert tda.rule_hits("\uf06c 環境\t保護\n\x0c計畫") == []


def test_both_answers_must_point_to_damage() -> None:
    assert tda.judge(_row("a", "1", "original", 0.9, TYPO))["strict"]
    mild = tda.judge(_row("a", "1", "original", 0.6, TYPO))
    assert mild["damaged"] and not mild["strict"] and mild["type"] == tda.TYPES[1]
    assert not tda.judge(_row("a", "1", "original", 0.9, TABLE))["damaged"]
    assert not tda.judge(_row("a", "1", "original", 0.4, TYPO))["damaged"]
    ruled = tda.judge({**_row("a", "1", "original", 0.1, CLEAN), "rules": ["control_character"]})
    assert ruled["damaged"] and ruled["strict"] and ruled["type"] is None


def test_summary_weights_agencies_and_renders() -> None:
    rows = [_row("甲", f"a{i}", "original", 0.9 if i < 5 else 0.1, TYPO) for i in range(10)]
    rows += [_row("乙", f"b{i}", "original", 0.1, CLEAN) for i in range(10)]
    rows += [
        _row("甲", "a0", "garble", 0.9, TYPO),  # original already flagged, so not counted
        _row("乙", "b0", "garble", 0.9, TYPO),
        _row("乙", "b1", "garble", 0.1, CLEAN),
    ]
    strata = {
        "甲": dict(chunks=300, drawn=30, eligible=30),
        "乙": dict(chunks=200, drawn=60, eligible=30),
        "丙": dict(chunks=500, drawn=100, eligible=0),
    }
    out = tda.summarize(rows, strata)
    assert out["agencies"]["甲"]["weight"] == pytest.approx(0.75)
    assert out["overall"]["suspected"]["rate"] == pytest.approx(0.375)
    assert list(out["out_of_scope"]) == ["丙"]
    assert out["population_share_in_scope"] == pytest.approx(0.4)
    low, high = out["overall"]["suspected"]["ci95"]
    assert low < 0.375 < high
    assert out["light_damage_by_kind"]["garble"]["n"] == 2
    assert out["light_damage_by_kind"]["garble"]["hits"] == 1
    report = tda.render(
        dict(
            out,
            snapshot_id="s",
            method=tda.METHOD,
            prompt_sha256="x",
            spot_check=tda.SPOT_CHECK,
            model=dict(weights_repo="w", weights_revision="r", runtime_repo="t", release="c"),
        )
    )
    assert "全部由 AI 完成" in report and "丙幾乎沒有" in report
    assert "| 甲 | 10 | 50.0% |" in report
    assert "高信心標記的 22 段裡，0 段完全正常，但只有 13 段是明顯損壞" in report


def test_attach_rejects_incomplete_results() -> None:
    def result(question: str, options: tuple[str, ...]) -> dict[str, Any]:
        return dict(
            sample_id="1",
            question=question,
            status="ok",
            options=list(options),
            probabilities=[1.0] + [0.0] * (len(options) - 1),
            weights_manifest_sha256=WEIGHTS_SHA,
        )

    good = [result("damage", OPTIONS), result("type", tda.TYPES)]
    rows: list[dict[str, Any]] = [{"sample_id": "1"}]
    tda.attach(rows, good)
    assert rows[0]["score"] == 1.0
    for bad in (good[:1], [good[0], good[0]], [good[0], {**good[1], "status": "failed"}]):
        with pytest.raises(ContentAuditError):
            tda.attach([{"sample_id": "1"}], bad)
