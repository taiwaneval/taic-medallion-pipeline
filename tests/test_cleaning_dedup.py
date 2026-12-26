"""Synthetic unit tests for TAI-704 cleaning, exact dedup, and MinHash pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import duckdb
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from analysis import cleaning_dedup as mod
from analysis.moe_share_reconciliation import load_agency_mapping
from taic_pipe.bronze.local_ingest import CHUNKS_SCHEMA, RESOURCES_SCHEMA
from taic_pipe.pii import PiiLeakError, scan_public_record_for_pii

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENCIES_PATH = REPO_ROOT / "analysis" / "moenv_agencies.json"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_row(
    *,
    rk: str,
    csha: str,
    org: str = "環境部",
    fsha: str | None = None,
    cat_hash: str | None = None,
    license_category: str = "taic-sovereign-only",
    allow_public: bool = False,
    format_route: str = "plain_text",
    parse_status: str = "ok",
    error_reason: str | None = None,
    char_count: int = 100,
    chunk_count: int = 1,
    official_token_count: int | None = 110,
    first_snapshot_id: str = "20261224",
) -> mod.ResourceRow:
    return mod.ResourceRow(
        rid=f"00000-{rk}",
        resource_key=rk,
        file_sha256=fsha or _sha(f"file-{rk}"),
        content_sha256=csha,
        catalog_hash=cat_hash,
        org_name=org,
        license_category=license_category,
        allow_public=allow_public,
        format_route=format_route,
        parse_status=parse_status,
        error_reason=error_reason,
        char_count=char_count,
        chunk_count=chunk_count,
        official_token_count=official_token_count,
        first_snapshot_id=first_snapshot_id,
    )


def _make_doc_metrics(
    *,
    char_raw: int = 100,
    char_cleaned: int = 100,
    gemma3_raw: int = 80,
    gemma3_cleaned: int = 80,
    qwen38_raw: int = 75,
    qwen38_cleaned: int = 75,
    dropped: bool = False,
    sig: tuple[int, ...] = (),
) -> mod.DocContentMetrics:
    return mod.DocContentMetrics(
        chunk_count_seen=1,
        char_raw=char_raw,
        char_cleaned=char_cleaned,
        unicode_w_chars=char_cleaned,
        gemma3_raw=gemma3_raw,
        gemma3_cleaned=gemma3_cleaned,
        qwen38_raw=qwen38_raw,
        qwen38_cleaned=qwen38_cleaned,
        is_clean_dropped_noise=dropped,
        clean_drop_reason="empty_after_clean" if dropped else None,
        shingle_signature=sig,
        norm_w_len=char_cleaned,
    )


def test_normalize_preserves_unicode_word_chars_including_thai() -> None:
    sample = "臺灣！ภาษาไทย 123 hello_WORLD — 日本語ひらがな。"
    norm = mod.normalize_for_shingles(sample)
    assert "臺灣" in norm
    assert "ภาษาไทย" in norm
    assert "123" in norm
    assert "hello_world" in norm
    assert "日本語ひらがな" in norm
    assert "！" not in norm
    assert "—" not in norm
    assert " " not in norm


def test_clean_and_flag_chunk_strips_noise_and_flags_residue() -> None:
    raw = (
        "{'text': '空氣品質監測\ufffd\x00\u200b報告<br/>"
        "<!-- comment --><div>表一</div>\n\n\n\n"
        "A|B|C|D\n"
        "1\t2\t3\t4\n"
        "c1,c2,c3,c4\n"
        "{text: inner}    end'}"
    )
    res = mod.clean_and_flag_chunk(raw, format_route="ocr_wrapped", chunk_index=0, chunk_count=1)
    assert res.ocr_wrapper_stripped_chars > 0
    assert res.fffd_count == 1
    assert res.control_char_count == 1
    assert res.zero_width_bom_count == 1
    assert res.html_tag_count == 4
    assert res.table_pipe_lines == 1
    assert res.table_tab_lines == 1
    assert res.table_csv_lines == 1
    assert res.interior_ocr_wrapper_hits == 1
    assert res.excess_ws_hits >= 2
    assert "\ufffd" not in res.cleaned_text
    assert "\x00" not in res.cleaned_text
    assert "<br/>" not in res.cleaned_text
    assert "空氣品質監測" in res.cleaned_text
    assert "表一" in res.cleaned_text


def test_streaming_minhash_matches_whole_document_across_windows() -> None:
    text = "環境部年度空氣品質監測與減碳執行成果報告" * 40 + "ภาษาไทย123456789" * 10
    perms = mod.build_minhash_permutations(64, seed=42)

    whole = mod.StreamingMinHasher(shingle_k=5, perms=perms, window_chars=1_000_000)
    whole.update(text)
    sig_whole = whole.finalize()

    windowed = mod.StreamingMinHasher(shingle_k=5, perms=perms, window_chars=25)
    for i in range(0, len(text), 17):
        windowed.update(text[i : i + 17])
    sig_windowed = windowed.finalize()

    assert sig_whole == sig_windowed
    assert whole.norm_w_len == windowed.norm_w_len


def test_minhash_config_validation_and_scurve() -> None:
    cfg = mod.MinHashConfig(num_perm=128, bands=16, rows=8, seed=7)
    assert abs(cfg.s_curve_inflection - 0.70710678) < 1e-4
    assert cfg.s_curve_prob(0.97) > 0.999
    with pytest.raises(ValueError, match="must equal num_perm"):
        mod.MinHashConfig(num_perm=128, bands=16, rows=4)


def test_dedup_s1_never_drops_both_copies_and_keeps_open_data() -> None:
    """TAI-501 regression s1: mutual high-similarity copies must keep exactly 1 rep."""
    mapping = load_agency_mapping(AGENCIES_PATH)
    r_priv = _make_row(rk="a-priv", csha="ca", org="環境部", allow_public=False, char_count=100)
    r_open = _make_row(
        rk="b-open",
        csha="cb",
        org="交通部",
        license_category="ogdl-1.0",
        allow_public=True,
        char_count=98,
    )
    docs = {
        "ca": _make_doc_metrics(char_raw=100, char_cleaned=100),
        "cb": _make_doc_metrics(char_raw=98, char_cleaned=98),
    }
    edges = [
        mod.CandidateEdge(
            u_csha="ca",
            v_csha="cb",
            est_jaccard=0.98,
            exact_jaccard=0.98,
            u_shingles=100,
            v_shingles=98,
            intersection=98,
        )
    ]
    out = mod.run_dedup_policy(
        [r_priv, r_open],
        doc_metrics=docs,
        verified_edges=edges,
        threshold=0.97,
        flag_threshold=0.80,
        policy="open_data_first",
        agency_mapping=mapping,
    )
    # Exactly one survives: the open-data copy from 交通部.
    assert out.cluster_assignments["cb"].role == "representative"
    assert out.cluster_assignments["ca"].role == "dropped"
    assert out.cluster_assignments["ca"].near_dup_of == "b-open"
    assert out.cross_org_near_groups == 1
    assert out.cross_org_near_dropped_docs == 1
    assert out.cross_license_near_groups == 1
    assert out.global_metrics["char"].final_retained == 98
    assert out.global_metrics["char"].near_dup_cross_org == 100
    out.global_metrics["char"].check_conservation()


def test_dedup_s2_retained_only_flagging_and_chain_cluster_membership() -> None:
    """TAI-501 regression s2: flag band compares ONLY against retained reps.

    Suppose:
    - A and B are near-duplicates (0.98) -> cluster {A, B}, B kept (open), A dropped.
    - D is in flag band (0.85) with DROPPED A, NOT with retained B.
    Under retained-only flagging, D must NOT be flagged against dropped A!
    Also test chain clustering A --0.98-- B --0.98-- C where (A, C) has no direct edge.
    """
    mapping = load_agency_mapping(AGENCIES_PATH)
    r_a = _make_row(rk="a", csha="ca", org="環境部", allow_public=False, char_count=100)
    r_b = _make_row(
        rk="b",
        csha="cb",
        org="交通部",
        license_category="ogdl-1.0",
        allow_public=True,
        char_count=100,
    )
    r_c = _make_row(rk="c", csha="cc", org="農業部", allow_public=False, char_count=100)
    r_d = _make_row(rk="d", csha="cd", org="經濟部", allow_public=False, char_count=100)
    docs = {c: _make_doc_metrics() for c in ("ca", "cb", "cc", "cd")}
    edges = [
        mod.CandidateEdge("ca", "cb", 0.98, 0.98, 100, 100, 98),
        mod.CandidateEdge("ca", "cc", 0.98, 0.98, 100, 100, 98),
        mod.CandidateEdge("ca", "cd", 0.85, 0.85, 100, 100, 85),  # only to dropped A!
    ]
    out = mod.run_dedup_policy(
        [r_a, r_b, r_c, r_d],
        doc_metrics=docs,
        verified_edges=edges,
        threshold=0.97,
        flag_threshold=0.80,
        policy="open_data_first",
        agency_mapping=mapping,
    )
    # Cluster {A, B, C} keeps B; A is direct, C is chain-linked.
    assert out.cluster_assignments["cb"].role == "representative"
    assert out.cluster_assignments["ca"].role == "dropped"
    assert out.cluster_assignments["ca"].link_type == "direct"
    assert out.cluster_assignments["cc"].role == "dropped"
    assert out.cluster_assignments["cc"].link_type == "chain"
    assert out.dropped_chain_doc_count == 1
    # D must stay singleton (NOT flagged against dropped A!).
    assert out.cluster_assignments["cd"].role == "singleton"
    assert out.cluster_assignments["cd"].near_dup_of is None
    assert out.flagged_doc_count == 0
    # Lowering threshold to 0.80 merges D into the cluster too.
    out_80 = mod.run_dedup_policy(
        [r_a, r_b, r_c, r_d],
        doc_metrics=docs,
        verified_edges=edges,
        threshold=0.80,
        flag_threshold=0.80,
        policy="open_data_first",
        agency_mapping=mapping,
    )
    assert out_80.cluster_assignments["cd"].role == "dropped"
    assert out_80.multi_member_cluster_count == 1


def test_yearbook_band_flagged_not_dropped_at_097() -> None:
    """Simulated yearbook pair (e.g. 112 vs 114, J=0.90) is flagged, not dropped at 0.97."""
    mapping = load_agency_mapping(AGENCIES_PATH)
    r_112 = _make_row(rk="y112", csha="c112", org="交通部", char_count=100)
    r_114 = _make_row(rk="y114", csha="c114", org="交通部", char_count=102)
    docs = {
        "c112": _make_doc_metrics(char_raw=100, char_cleaned=100),
        "c114": _make_doc_metrics(char_raw=102, char_cleaned=102),
    }
    edges = [mod.CandidateEdge("c112", "c114", 0.90, 0.90, 100, 102, 91)]
    out = mod.run_dedup_policy(
        [r_112, r_114],
        doc_metrics=docs,
        verified_edges=edges,
        threshold=0.97,
        flag_threshold=0.80,
        policy="open_data_first",
        agency_mapping=mapping,
    )
    assert out.global_metrics["char"].final_retained == 202
    assert out.flagged_doc_count == 1
    assert out.cluster_assignments["c112"].role == "flagged"
    assert out.cluster_assignments["c112"].near_dup_of == "y114"


def test_exact_key_comparison_subsumption_and_retention_policies() -> None:
    r1 = _make_row(rk="r1", csha="c1", fsha="f1", cat_hash="h1", org="環境部", allow_public=False)
    r2 = _make_row(
        rk="r2",
        csha="c1",
        fsha="f2",
        cat_hash="h2",
        org="交通部",
        license_category="ogdl-1.0",
        allow_public=True,
    )
    cmp = mod.compute_exact_key_comparison([r1, r2])
    assert cmp["content_sha256"]["unique_keys"] == 1
    assert cmp["catalog_hash"]["unique_keys"] == 2
    assert cmp["relation_hash_vs_content_sha256"]["content_sha256_subsumes_catalog_hash"] is True
    assert cmp["relation_hash_vs_content_sha256"]["same_content_diff_hash_groups"] == 1

    mapping = load_agency_mapping(AGENCIES_PATH)
    docs = {"c1": _make_doc_metrics()}
    out_open = mod.run_dedup_policy(
        [r1, r2],
        doc_metrics=docs,
        verified_edges=[],
        threshold=0.97,
        flag_threshold=0.80,
        policy="open_data_first",
        agency_mapping=mapping,
    )
    out_moe = mod.run_dedup_policy(
        [r1, r2],
        doc_metrics=docs,
        verified_edges=[],
        threshold=0.97,
        flag_threshold=0.80,
        policy="moenv_first",
        agency_mapping=mapping,
    )
    assert out_open.exact_rep_by_csha["c1"].org_name == "交通部"
    assert out_moe.exact_rep_by_csha["c1"].org_name == "環境部"


def test_end_to_end_synthetic_duckdb_pipeline_and_pii_scan(tmp_path: Path) -> None:
    db_dir = tmp_path / "duck"
    db_dir.mkdir()
    out_dir = tmp_path / "out"
    audit_dir = tmp_path / "local_audit"

    base_text = "".join(
        f"第{i:03d}筆環境監測站點{i * 7}號年度統計分析報告摘要說明。" for i in range(25)
    )
    near_text = base_text + "附註頁碼一。"
    distinct_text = "文化部博物館數位典藏與傳統戲曲保存推廣活動，提供大眾線上展覽與教育教材。" * 5

    texts_by_rk = {
        "rk-exact-a": base_text,
        "rk-exact-b": base_text,  # exact dup, open data from 交通部
        "rk-near": near_text,  # near dup cross-org
        "rk-ocr": "{'text': '" + distinct_text + "'}",
        "rk-empty": "   \n  ",
        "rk-noise": "!!! --- ...",
    }
    res_rows = [
        (
            "r-1",
            "rk-exact-a",
            "f1",
            _sha(base_text),
            "h1",
            "環境部",
            "taic-sovereign-only",
            False,
            "plain_text",
            "ok",
            None,
            len(base_text),
            1,
            200,
        ),
        (
            "r-2",
            "rk-exact-b",
            "f2",
            _sha(base_text),
            "h1",
            "交通部",
            "ogdl-1.0",
            True,
            "plain_text",
            "ok",
            None,
            len(base_text),
            1,
            200,
        ),
        (
            "r-3",
            "rk-near",
            "f3",
            _sha(near_text),
            "h3",
            "農業部",
            "taic-sovereign-only",
            False,
            "plain_text",
            "ok",
            None,
            len(near_text),
            1,
            205,
        ),
        (
            "r-4",
            "rk-ocr",
            "f4",
            _sha(distinct_text),
            "h4",
            "環境部",
            "taic-sovereign-only",
            False,
            "ocr_wrapped",
            "ok",
            None,
            len(texts_by_rk["rk-ocr"]),
            1,
            210,
        ),
        (
            "r-5",
            "rk-empty",
            "f5",
            _sha("   \n  "),
            "h5",
            "環境部",
            "taic-sovereign-only",
            False,
            "empty",
            "ok",
            None,
            6,
            0,
            0,
        ),
        (
            "r-6",
            "rk-noise",
            "f6",
            _sha("!!! --- ..."),
            "h6",
            "內政部",
            "taic-sovereign-only",
            False,
            "plain_text",
            "ok",
            None,
            11,
            1,
            5,
        ),
    ]

    res_table = pa.table(
        {
            "rid": [r[0] for r in res_rows],
            "resource_key": [r[1] for r in res_rows],
            "file_sha256": [r[2] for r in res_rows],
            "content_sha256": [r[3] for r in res_rows],
            "file_size_bytes": [r[11] for r in res_rows],
            "snapshot_ids": [["20261224"] for _ in res_rows],
            "first_snapshot_id": ["20261224" for _ in res_rows],
            "last_snapshot_id": ["20261224" for _ in res_rows],
            "snapshot_count": [1 for _ in res_rows],
            "is_latest_version": [True for _ in res_rows],
            "in_catalog": [True for _ in res_rows],
            "pid": ["p1" for _ in res_rows],
            "org_name": [r[5] for r in res_rows],
            "license_category": [r[6] for r in res_rows],
            "allow_public": [r[7] for r in res_rows],
            "char_count": [r[11] for r in res_rows],
            "chunk_count": [r[12] for r in res_rows],
            "official_token_count": [r[13] for r in res_rows],
            "hash": [r[4] for r in res_rows],
            "format_route": [r[8] for r in res_rows],
            "parse_status": [r[9] for r in res_rows],
            "error_reason": [r[10] for r in res_rows],
            "parser_mode": ["json_loads" for _ in res_rows],
            "source_zip": ["taic-20261224.zip" for _ in res_rows],
        },
        schema=RESOURCES_SCHEMA,
    )
    pq.write_table(res_table, str(db_dir / "resources.parquet"))

    chk_rows = [
        (r[0], r[1], r[2], 0, texts_by_rk[r[1]], len(texts_by_rk[r[1]]), _sha(texts_by_rk[r[1]]))
        for r in res_rows
        if r[12] > 0
    ]
    chk_table = pa.table(
        {
            "rid": [c[0] for c in chk_rows],
            "resource_key": [c[1] for c in chk_rows],
            "file_sha256": [c[2] for c in chk_rows],
            "chunk_index": [c[3] for c in chk_rows],
            "text": [c[4] for c in chk_rows],
            "char_count": [c[5] for c in chk_rows],
            "chunk_hash": [c[6] for c in chk_rows],
        },
        schema=CHUNKS_SCHEMA,
    )
    pq.write_table(chk_table, str(db_dir / "chunks.parquet"))

    res_p = (db_dir / "resources.parquet").as_posix()
    chk_p = (db_dir / "chunks.parquet").as_posix()
    con = duckdb.connect(str(db_dir / "taic_local.duckdb"))
    con.execute(f"CREATE VIEW resources AS SELECT * FROM read_parquet('{res_p}')")
    con.execute(f"CREATE VIEW chunks AS SELECT * FROM read_parquet('{chk_p}')")
    con.close()

    (db_dir / "local_snapshot_manifest.json").write_text(
        json.dumps(
            {
                "snapshots": [
                    {
                        "snapshot_id": "20261224",
                        "snapshot_zip_sha256": "deadbeef" * 8,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    cfg = mod.MinHashConfig(
        shingle_k=5,
        num_perm=128,
        bands=32,
        rows=4,
        seed=42,
        drop_threshold=0.95,
        flag_threshold=0.80,
        sensitivity_thresholds=(0.80, 0.90, 0.95),
    )
    summary = mod.run_pipeline(
        duckdb_root=db_dir,
        agencies_path=AGENCIES_PATH,
        output_dir=out_dir,
        local_audit_dir=audit_dir,
        snapshot_id="20261224",
        config=cfg,
        use_tokenizers=False,
        max_threads=1,
    )

    assert summary["format_and_anomalies"]["empty_breakdown"]["whitespace_only"] == 1
    assert summary["format_and_anomalies"]["clean_drop_reasons"]["below_min_unicode_w_10"] == 1
    assert summary["chunk_exact_dedup"]["cross_org_chunk_groups"] == 1
    assert summary["main_outcome"]["cross_org_exact_groups"] == 1
    assert summary["main_outcome"]["cross_org_near_groups"] == 1
    assert summary["main_outcome"]["global_metrics"]["char"]["exact_dup_cross_org"] == len(
        base_text
    )

    # All public outputs must exist and pass fail-closed PII scan with zero body text.
    for fname in (
        mod.SUMMARY_FILENAME,
        mod.REPORT_FILENAME,
        mod.RETENTION_SVG_FILENAME,
        mod.SENSITIVITY_SVG_FILENAME,
    ):
        content = (out_dir / fname).read_text(encoding="utf-8")
        scan_public_record_for_pii(content)
        assert "文化部博物館數位典藏" not in content
        assert "環境監測站點" not in content

    # Local audit dir gets cluster JSONL & manifest.
    assert (audit_dir / "clusters_t097.jsonl").is_file()
    assert (audit_dir / "run_manifest.json").is_file()


def test_pii_guard_rejects_leaked_email_on_atomic_write(tmp_path: Path) -> None:
    with pytest.raises(PiiLeakError):
        mod._atomic_write_text(tmp_path / "bad.md", "contact test@example.com")
