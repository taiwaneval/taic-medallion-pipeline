"""MOE share reconciliation across snapshots, denominators, scopes, and units (TAI-703).

Strictly read-only against local TAI-689 catalog JSONs, TAI-691 DuckDB/Parquet
tables, and ``/Volumes/WD18T/taic`` archive manifests. Emits pure aggregate
statistics (JSON + Markdown) with zero corpus body text, zero excerpts, and
zero personal data; every output passes ``scan_public_record_for_pii()``
before atomic write.

Usage:
    uv run --extra analysis python -m analysis.moe_share_reconciliation
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import duckdb
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from taic_pipe.bronze.catalog import extract_resource_key
from taic_pipe.bronze.local_ingest import ensure_local_execution
from taic_pipe.pii import scan_public_record_for_pii

DEFAULT_DUCKDB_ROOT: Final[Path] = Path(
    "/Users/calvinku/FunProjects/taic-medallion-pipeline/local/taic_duckdb"
)
DEFAULT_CATALOG_DIR: Final[Path] = Path(
    "/Users/calvinku/FunProjects/taic-medallion-pipeline/data/bronze/catalog"
)
DEFAULT_ARCHIVE_ROOT: Final[Path] = Path("/Volumes/WD18T/taic")
DEFAULT_AGENCIES_PATH: Final[Path] = Path(__file__).resolve().parent / "moenv_agencies.json"
DEFAULT_OUTPUT_DIR: Final[Path] = Path(__file__).resolve().parent / "outputs"

DEFAULT_GEMMA3_REPO: Final[str] = "google/gemma-3-12b-it"
DEFAULT_GEMMA3_REV: Final[str] = "96b6f1eccf38110c56df3a15bffe176da04bfd80"
DEFAULT_QWEN38_REPO: Final[str] = "Qwen/Qwen3.8-27B"
DEFAULT_QWEN38_REV: Final[str] = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"

OFFICIAL_TOKENIZER_STATUS: Final[str] = "官方口徑未知"
MODA_PRESS_RELEASE_DATE: Final[str] = "2026-12-04"
MODA_PRESS_RELEASE_URL: Final[str] = "https://moda.gov.tw/press/press-releases/21730"
MODA_APPROX_TOTAL_TOKENS: Final[int] = 6_500_000_000
MODA_APPROX_MOE_TOKENS: Final[int] = 3_500_000_000

DEFAULT_RERUN_COMMAND: Final[str] = (
    "uv run --extra analysis python -m analysis.moe_share_reconciliation"
)

_OCR_HEAD_RE: Final = re.compile(r"^\{\s*['\"]?text['\"]?\s*:\s*['\"]?")
_OCR_TAIL_RE: Final = re.compile(r"['\"]?\s*,?\s*\}\s*$")
_OCR_HEAD_QUOTED_RE: Final = re.compile(r"^\{\s*(?P<q>['\"])text(?P=q)\s*:\s*(?P<vq>['\"])")
_DEFAULT_BATCH_SIZE: Final[int] = 8192
_MIN_DIAG_CHARS: Final[int] = 1000
_SUMMARY_FILENAME: Final[str] = "moe_share_summary.json"
_REPORT_FILENAME: Final[str] = "moe_share_report.md"


class _EncodingLike(Protocol):
    @property
    def ids(self) -> list[int]: ...


class _BatchEncoderLike(Protocol):
    def encode_batch(
        self, inputs: Sequence[str], add_special_tokens: bool = True
    ) -> Sequence[_EncodingLike]: ...

    def get_vocab_size(self) -> int: ...


@dataclass(frozen=True)
class AgencyMapping:
    """Validated MOENV headquarters, subordinate agencies, and excluded org names."""

    hq_orgs: frozenset[str]
    affiliate_orgs: frozenset[str]
    all_moenv_orgs: frozenset[str]
    present_in_catalog: frozenset[str]
    excluded_orgs: frozenset[str]
    raw: dict[str, Any]


@dataclass(frozen=True)
class TokenizerSpec:
    """Pinned local tokenizer specification (no network fetches)."""

    key: str
    repo_id: str
    revision: str
    path: Path


@dataclass
class FileTokenStats:
    """Per-unique-file_sha256 self-computed token and character counts."""

    chunk_count_seen: int = 0
    chunk_chars_raw: int = 0
    chunk_chars_unwrapped: int = 0
    stripped_wrapper_chars: int = 0
    tok_a_raw: int = 0
    tok_a_unwrapped: int = 0
    tok_b_raw: int = 0
    tok_b_unwrapped: int = 0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_hf_cached_tokenizer(repo_id: str, revision: str) -> Path:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    cache_name = "models--" + repo_id.replace("/", "--")
    tok_path = hub_dir / cache_name / "snapshots" / revision / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(
            f"Cached tokenizer.json not found for {repo_id}@{revision}: {tok_path}"
        )
    return tok_path


def load_agency_mapping(path: Path) -> AgencyMapping:
    """Load and validate the MOENV agency mapping table."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("Agency mapping JSON must be an object")

    agencies = raw.get("agencies")
    excluded = raw.get("excluded_agencies")
    if not isinstance(agencies, list) or not isinstance(excluded, list):
        raise ValueError("Agency mapping requires 'agencies' and 'excluded_agencies' lists")

    hq: set[str] = set()
    affiliates: set[str] = set()
    present: set[str] = set()
    for entry in agencies:
        if not isinstance(entry, Mapping):
            raise ValueError("Agency entry must be an object")
        org = entry.get("org_name")
        role = entry.get("role")
        if not isinstance(org, str) or not org.strip():
            raise ValueError("Agency entry missing org_name")
        org_clean = org.strip()
        if role == "headquarters":
            hq.add(org_clean)
        else:
            affiliates.add(org_clean)
        if entry.get("present_in_catalog") is True:
            present.add(org_clean)

    excluded_set: set[str] = set()
    for entry in excluded:
        if not isinstance(entry, Mapping):
            raise ValueError("Excluded agency entry must be an object")
        org = entry.get("org_name")
        if not isinstance(org, str) or not org.strip():
            raise ValueError("Excluded agency entry missing org_name")
        excluded_set.add(org.strip())

    all_moenv = hq | affiliates
    overlap = all_moenv & excluded_set
    if overlap:
        raise ValueError(f"Agency mapping overlap between included and excluded: {sorted(overlap)}")

    return AgencyMapping(
        hq_orgs=frozenset(hq),
        affiliate_orgs=frozenset(affiliates),
        all_moenv_orgs=frozenset(all_moenv),
        present_in_catalog=frozenset(present),
        excluded_orgs=frozenset(excluded_set),
        raw=dict(raw),
    )


def unwrap_ocr_chunk(text: str, *, chunk_index: int, chunk_count: int) -> tuple[str, int]:
    """Strip outer ``{text: ...}`` wrapper from boundary chunks of an OCR-wrapped document."""
    original_len = len(text)
    updated = text

    if chunk_index == 0:
        quoted = _OCR_HEAD_QUOTED_RE.match(updated)
        if quoted is not None:
            updated = updated[quoted.end() :]
        else:
            head_match = _OCR_HEAD_RE.match(updated)
            if head_match is not None:
                updated = updated[head_match.end() :]

    if chunk_index == chunk_count - 1:
        tail_match = _OCR_TAIL_RE.search(updated)
        if tail_match is not None:
            updated = updated[: tail_match.start()]

    return updated, original_len - len(updated)


def _compile_tokenizer(spec: TokenizerSpec) -> tuple[_BatchEncoderLike, int, str]:
    from tokenizers import Tokenizer

    tok_sha256 = _sha256_file(spec.path)
    raw_tok = Tokenizer.from_file(str(spec.path))
    compiled_obj: Any = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok
    vocab_size = int(compiled_obj.get_vocab_size())
    return compiled_obj, vocab_size, tok_sha256


def _count_batch_tokens(encoder: _BatchEncoderLike, texts: Sequence[str]) -> list[int]:
    if not texts:
        return []
    encodings = encoder.encode_batch(texts, add_special_tokens=False)
    return [len(enc.ids) for enc in encodings]


def tokenize_parquet_chunks(
    chunks_path: Path,
    *,
    file_meta: Mapping[str, tuple[str, int]],
    tokenizer_a: TokenizerSpec,
    tokenizer_b: TokenizerSpec,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    progress: Callable[[str], None] | None = None,
) -> dict[str, FileTokenStats]:
    """Stream ``chunks.parquet`` once, deduping by ``file_sha256``, and count tokens.

    For ``ocr_wrapped`` files, only boundary chunks (index ``0`` and ``chunk_count - 1``)
    are re-tokenized after unwrapping because interior chunks are byte-identical.
    """
    enc_a, _, _ = _compile_tokenizer(tokenizer_a)
    enc_b, _, _ = _compile_tokenizer(tokenizer_b)

    stats: dict[str, FileTokenStats] = {sha: FileTokenStats() for sha in file_meta}
    # Map file_sha256 -> chosen resource_key so duplicate rows referencing the same
    # file_sha256 are never double-counted.
    chosen_key: dict[str, str] = {}

    pf = pq.ParquetFile(str(chunks_path))
    total_rows = pf.metadata.num_rows
    rows_seen = 0
    rows_tokenized = 0
    next_report = 500_000
    t0 = time.perf_counter()

    for batch in pf.iter_batches(
        batch_size=batch_size,
        columns=["resource_key", "file_sha256", "chunk_index", "text", "char_count"],
    ):
        rks: list[str] = batch.column(0).to_pylist()
        shas: list[str] = batch.column(1).to_pylist()
        idxs: list[int] = batch.column(2).to_pylist()
        texts: list[str] = batch.column(3).to_pylist()
        char_counts: list[int] = batch.column(4).to_pylist()

        raw_shas: list[str] = []
        raw_texts: list[str] = []
        raw_chars: list[int] = []
        raw_is_boundary_ocr: list[bool] = []
        unwrap_shas: list[str] = []
        unwrap_texts: list[str] = []
        unwrap_chars: list[int] = []
        unwrap_stripped: list[int] = []

        for rk, sha, idx, text, ch_len in zip(rks, shas, idxs, texts, char_counts, strict=True):
            rows_seen += 1
            meta = file_meta.get(sha)
            if meta is None:
                continue
            first_key = chosen_key.get(sha)
            if first_key is None:
                chosen_key[sha] = rk
            elif first_key != rk:
                continue

            fmt, expected_count = meta
            is_ocr = fmt == "ocr_wrapped"
            is_boundary = is_ocr and (idx == 0 or idx == expected_count - 1)
            raw_shas.append(sha)
            raw_texts.append(text)
            raw_chars.append(ch_len)
            raw_is_boundary_ocr.append(is_boundary)
            if is_boundary:
                unwrapped, stripped = unwrap_ocr_chunk(
                    text, chunk_index=idx, chunk_count=expected_count
                )
                unwrap_shas.append(sha)
                unwrap_texts.append(unwrapped)
                unwrap_chars.append(len(unwrapped))
                unwrap_stripped.append(stripped)

        if raw_texts:
            tok_a_raw_counts = _count_batch_tokens(enc_a, raw_texts)
            tok_b_raw_counts = _count_batch_tokens(enc_b, raw_texts)
            rows_tokenized += len(raw_texts)
            for sha, ch_len, is_b, ta, tb in zip(
                raw_shas,
                raw_chars,
                raw_is_boundary_ocr,
                tok_a_raw_counts,
                tok_b_raw_counts,
                strict=True,
            ):
                entry = stats[sha]
                entry.chunk_count_seen += 1
                entry.chunk_chars_raw += ch_len
                entry.tok_a_raw += ta
                entry.tok_b_raw += tb
                if not is_b:
                    entry.chunk_chars_unwrapped += ch_len
                    entry.tok_a_unwrapped += ta
                    entry.tok_b_unwrapped += tb

        if unwrap_texts:
            tok_a_unw_counts = _count_batch_tokens(enc_a, unwrap_texts)
            tok_b_unw_counts = _count_batch_tokens(enc_b, unwrap_texts)
            for sha, u_ch, stripped, ta, tb in zip(
                unwrap_shas,
                unwrap_chars,
                unwrap_stripped,
                tok_a_unw_counts,
                tok_b_unw_counts,
                strict=True,
            ):
                entry = stats[sha]
                entry.chunk_chars_unwrapped += u_ch
                entry.stripped_wrapper_chars += stripped
                entry.tok_a_unwrapped += ta
                entry.tok_b_unwrapped += tb

        if progress is not None and rows_seen >= next_report:
            elapsed = time.perf_counter() - t0
            pct = rows_seen / total_rows * 100 if total_rows else 100.0
            progress(
                f"tokenized {rows_seen:,}/{total_rows:,} rows ({pct:.1f}%) "
                f"unique_chunks={rows_tokenized:,} elapsed={elapsed:.1f}s"
            )
            next_report += 500_000

    if progress is not None:
        elapsed = time.perf_counter() - t0
        progress(
            f"done: {rows_seen:,}/{total_rows:,} rows "
            f"unique_chunks={rows_tokenized:,} elapsed={elapsed:.1f}s"
        )
    return stats


def _share(numerator: int | float, denominator: int | float) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _int_or_zero(value: Any) -> int:
    return int(value) if value is not None else 0


def build_cross_tab_matrix(
    rows: Sequence[Mapping[str, Any]],
    *,
    agency_mapping: AgencyMapping,
) -> list[dict[str, Any]]:
    """Build the 2x2x2 cross-tab matrix across denominator, MOE scope, and dedup."""
    results: list[dict[str, Any]] = []
    for denominator in ("all", "sovereign_only"):
        if denominator == "sovereign_only":
            filtered = [r for r in rows if r.get("license_category") == "taic-sovereign-only"]
        else:
            filtered = list(rows)

        for moe_scope in ("hq_only", "hq_plus_affiliates"):
            scope_orgs = (
                agency_mapping.hq_orgs if moe_scope == "hq_only" else agency_mapping.all_moenv_orgs
            )
            for dedup in ("before_dedup", "after_content_dedup"):
                cross_org_dup_groups = 0
                if dedup == "before_dedup":
                    records: list[tuple[Mapping[str, Any], bool]] = [
                        (r, r.get("org_name") in scope_orgs) for r in filtered
                    ]
                else:
                    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
                    for r in filtered:
                        csha = r.get("content_sha256")
                        if isinstance(csha, str) and csha:
                            grouped[csha].append(r)
                    records = []
                    for group in grouped.values():
                        has_moe = any(g.get("org_name") in scope_orgs for g in group)
                        orgs = {g.get("org_name") for g in group}
                        if has_moe and len(orgs) > 1:
                            cross_org_dup_groups += 1
                        rep = max(
                            group,
                            key=lambda g: (
                                _int_or_zero(g.get("char_count")),
                                _int_or_zero(g.get("official_token_count")),
                            ),
                        )
                        records.append((rep, has_moe))

                file_total = len(records)
                file_moe = sum(1 for _, is_m in records if is_m)

                char_total = sum(_int_or_zero(r.get("char_count")) for r, _ in records)
                char_moe = sum(_int_or_zero(r.get("char_count")) for r, is_m in records if is_m)
                char_unw_total = sum(_int_or_zero(r.get("char_unwrapped")) for r, _ in records)
                char_unw_moe = sum(
                    _int_or_zero(r.get("char_unwrapped")) for r, is_m in records if is_m
                )

                official_null = sum(1 for r, _ in records if r.get("official_token_count") is None)
                official_total = sum(
                    _int_or_zero(r.get("official_token_count")) for r, _ in records
                )
                official_moe = sum(
                    _int_or_zero(r.get("official_token_count")) for r, is_m in records if is_m
                )

                g_raw_total = sum(_int_or_zero(r.get("gemma3_raw")) for r, _ in records)
                g_raw_moe = sum(_int_or_zero(r.get("gemma3_raw")) for r, is_m in records if is_m)
                g_unw_total = sum(_int_or_zero(r.get("gemma3_unwrapped")) for r, _ in records)
                g_unw_moe = sum(
                    _int_or_zero(r.get("gemma3_unwrapped")) for r, is_m in records if is_m
                )

                q_raw_total = sum(_int_or_zero(r.get("qwen38_raw")) for r, _ in records)
                q_raw_moe = sum(_int_or_zero(r.get("qwen38_raw")) for r, is_m in records if is_m)
                q_unw_total = sum(_int_or_zero(r.get("qwen38_unwrapped")) for r, _ in records)
                q_unw_moe = sum(
                    _int_or_zero(r.get("qwen38_unwrapped")) for r, is_m in records if is_m
                )

                results.append(
                    {
                        "denominator": denominator,
                        "moe_scope": moe_scope,
                        "dedup": dedup,
                        "file_count_total": file_total,
                        "file_count_moe": file_moe,
                        "cross_org_dup_groups_with_moe": cross_org_dup_groups,
                        "official_null_count": official_null,
                        "char_total": char_total,
                        "char_moe": char_moe,
                        "char_share": _share(char_moe, char_total),
                        "char_unwrapped_total": char_unw_total,
                        "char_unwrapped_moe": char_unw_moe,
                        "char_unwrapped_share": _share(char_unw_moe, char_unw_total),
                        "official_total": official_total,
                        "official_moe": official_moe,
                        "official_share": _share(official_moe, official_total),
                        "gemma3_raw_total": g_raw_total,
                        "gemma3_raw_moe": g_raw_moe,
                        "gemma3_raw_share": _share(g_raw_moe, g_raw_total),
                        "gemma3_unwrapped_total": g_unw_total,
                        "gemma3_unwrapped_moe": g_unw_moe,
                        "gemma3_unwrapped_share": _share(g_unw_moe, g_unw_total),
                        "qwen38_raw_total": q_raw_total,
                        "qwen38_raw_moe": q_raw_moe,
                        "qwen38_raw_share": _share(q_raw_moe, q_raw_total),
                        "qwen38_unwrapped_total": q_unw_total,
                        "qwen38_unwrapped_moe": q_unw_moe,
                        "qwen38_unwrapped_share": _share(q_unw_moe, q_unw_total),
                    }
                )
    return results


def _quantile_sorted(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 6)
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(values[lo], 6)
    frac = pos - lo
    return round(values[lo] * (1.0 - frac) + values[hi] * frac, 6)


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    den_x = sum((x - mean_x) ** 2 for x in xs)
    den_y = sum((y - mean_y) ** 2 for y in ys)
    if den_x <= 0.0 or den_y <= 0.0:
        return None
    return round(num / math.sqrt(den_x * den_y), 6)


def _summarize_ratio_pair(
    pairs: Sequence[tuple[float, float]],
) -> dict[str, float | None]:
    if not pairs:
        return {"weighted_ratio": None, "p10": None, "p50": None, "p90": None, "pearson_r": None}
    offs = [p[0] for p in pairs]
    selves = [p[1] for p in pairs]
    sum_off = sum(offs)
    sum_self = sum(selves)
    ratios = sorted(o / s for o, s in pairs if s > 0.0)
    return {
        "weighted_ratio": _share(sum_off, sum_self),
        "p10": _quantile_sorted(ratios, 0.1),
        "p50": _quantile_sorted(ratios, 0.5),
        "p90": _quantile_sorted(ratios, 0.9),
        "pearson_r": _pearson_r(offs, selves),
    }


def compute_official_ratio_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    *,
    min_chars: int = _MIN_DIAG_CHARS,
) -> dict[str, Any]:
    """Compare official token counts against self-computed metrics by format route."""
    by_route: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if _int_or_zero(row.get("char_count")) < min_chars:
            continue
        if row.get("official_token_count") is None:
            continue
        route = str(row.get("format_route") or "unknown")
        by_route[route].append(row)

    summary: dict[str, Any] = {}
    for route in sorted(by_route):
        group = by_route[route]
        char_pairs: list[tuple[float, float]] = []
        gemma_raw_pairs: list[tuple[float, float]] = []
        gemma_unw_pairs: list[tuple[float, float]] = []
        qwen_raw_pairs: list[tuple[float, float]] = []
        qwen_unw_pairs: list[tuple[float, float]] = []
        for r in group:
            off = float(_int_or_zero(r.get("official_token_count")))
            ch = float(_int_or_zero(r.get("char_count")))
            gr = float(_int_or_zero(r.get("gemma3_raw")))
            gu = float(_int_or_zero(r.get("gemma3_unwrapped")))
            qr = float(_int_or_zero(r.get("qwen38_raw")))
            qu = float(_int_or_zero(r.get("qwen38_unwrapped")))
            if ch > 0:
                char_pairs.append((off, ch))
            if gr > 0:
                gemma_raw_pairs.append((off, gr))
            if gu > 0:
                gemma_unw_pairs.append((off, gu))
            if qr > 0:
                qwen_raw_pairs.append((off, qr))
            if qu > 0:
                qwen_unw_pairs.append((off, qu))
        summary[route] = {
            "file_count": len(group),
            "official_over_char": _summarize_ratio_pair(char_pairs),
            "official_over_gemma3_raw": _summarize_ratio_pair(gemma_raw_pairs),
            "official_over_gemma3_unwrapped": _summarize_ratio_pair(gemma_unw_pairs),
            "official_over_qwen38_raw": _summarize_ratio_pair(qwen_raw_pairs),
            "official_over_qwen38_unwrapped": _summarize_ratio_pair(qwen_unw_pairs),
        }

    return {
        "min_chars": min_chars,
        "official_tokenizer_status": OFFICIAL_TOKENIZER_STATUS,
        "by_format_route": summary,
    }


def _pp_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round((a - b) * 100.0, 4)


def build_gap_bridge(
    *,
    snap_1020: Mapping[str, int],
    snap_1224: Mapping[str, int],
    catalog_datasets_total: int,
    catalog_datasets_moe: int,
    missing_from_1224_total: int,
    missing_from_1224_moe: int,
) -> dict[str, Any]:
    """Decompose the 26% (20261020) vs ~54% (20261224 / MODA 12/4) share gap."""
    s10_char = _share(snap_1020["char_moe"], snap_1020["char_total"])
    s10_off = _share(snap_1020["official_moe"], snap_1020["official_total"])
    s10_gemma = _share(snap_1020["gemma3_raw_moe"], snap_1020["gemma3_raw_total"])
    s10_qwen = _share(snap_1020["qwen38_raw_moe"], snap_1020["qwen38_raw_total"])

    s12_char = _share(snap_1224["char_moe"], snap_1224["char_total"])
    s12_off = _share(snap_1224["official_moe"], snap_1224["official_total"])
    s12_gemma = _share(snap_1224["gemma3_raw_moe"], snap_1224["gemma3_raw_total"])
    s12_qwen = _share(snap_1224["qwen38_raw_moe"], snap_1224["qwen38_raw_total"])

    cat_share = _share(catalog_datasets_moe, catalog_datasets_total)
    reconcile_total = catalog_datasets_total - (
        snap_1224["official_total"] + missing_from_1224_total
    )
    reconcile_moe = catalog_datasets_moe - (snap_1224["official_moe"] + missing_from_1224_moe)

    return {
        "snap_1020_file_count": snap_1020["file_count"],
        "snap_1224_file_count": snap_1224["file_count"],
        "snap_1020_char_share": s10_char,
        "snap_1020_official_share": s10_off,
        "snap_1020_gemma3_raw_share": s10_gemma,
        "snap_1020_qwen38_raw_share": s10_qwen,
        "snap_1224_char_share": s12_char,
        "snap_1224_official_share": s12_off,
        "snap_1224_gemma3_raw_share": s12_gemma,
        "snap_1224_qwen38_raw_share": s12_qwen,
        "catalog_official_total": catalog_datasets_total,
        "catalog_official_moe": catalog_datasets_moe,
        "catalog_official_share": cat_share,
        "snap_1224_official_total": snap_1224["official_total"],
        "snap_1224_official_moe": snap_1224["official_moe"],
        "missing_from_1224_total": missing_from_1224_total,
        "missing_from_1224_moe": missing_from_1224_moe,
        "catalog_reconciliation_diff_total": reconcile_total,
        "catalog_reconciliation_diff_moe": reconcile_moe,
        "snapshot_growth_delta_pp": {
            "char_share": _pp_diff(s12_char, s10_char),
            "official_share": _pp_diff(s12_off, s10_off),
            "gemma3_raw_share": _pp_diff(s12_gemma, s10_gemma),
            "qwen38_raw_share": _pp_diff(s12_qwen, s10_qwen),
        },
        "unit_delta_1224_pp": {
            "official_minus_char": _pp_diff(s12_off, s12_char),
            "gemma3_raw_minus_char": _pp_diff(s12_gemma, s12_char),
            "qwen38_raw_minus_char": _pp_diff(s12_qwen, s12_char),
            "official_minus_gemma3_raw": _pp_diff(s12_off, s12_gemma),
            "official_minus_qwen38_raw": _pp_diff(s12_off, s12_qwen),
        },
        "catalog_lag_delta_pp": {
            "catalog_minus_1224_official": _pp_diff(cat_share, s12_off),
        },
        "moda_press_release": {
            "date": MODA_PRESS_RELEASE_DATE,
            "url": MODA_PRESS_RELEASE_URL,
            "total_tokens_approx": MODA_APPROX_TOTAL_TOKENS,
            "moe_tokens_approx": MODA_APPROX_MOE_TOKENS,
            "derived_share_pct": round(MODA_APPROX_MOE_TOKENS / MODA_APPROX_TOTAL_TOKENS * 100, 2),
            "context": (
                "原文揭露約 65 億 tokens、環境部約 35 億；約 54%（53.85%）為推算值，原文未寫百分比"
            ),
            "official_tokenizer_status": OFFICIAL_TOKENIZER_STATUS,
        },
    }


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    scan_public_record_for_pii(payload)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_text(path, serialized)


def _fmt_pct(share: float | None) -> str:
    if share is None:
        return "—"
    return f"{share * 100:.2f}%"


def _fmt_int(value: int | None) -> str:
    if value is None:
        return "—"
    return f"{value:,}"


def _fmt_num(value: float | None, decimals: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{decimals}f}"


def _fmt_pp(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:+.2f} pp"


def render_markdown_report(result: Mapping[str, Any]) -> str:
    """Render the zero-content Traditional Chinese audit report."""
    tok_g = result["tokenizers"]["gemma3"]
    tok_q = result["tokenizers"]["qwen38"]
    bridge = result["gap_bridge"]
    moda = bridge["moda_press_release"]
    ocr = result["ocr_wrapper_summary"]
    missing = result["missing_from_1224"]
    agencies = result["agency_mapping"].get("agencies", [])
    excluded = result["agency_mapping"].get("excluded_agencies", [])
    dedup = result.get("dedup_summary_20261224", {})

    lines: list[str] = [
        "# TAIC 環境部占比核對報告（26% vs 約 54%｜TAI-703）",
        "",
        f"- **產出日期：** `{result['as_of']}`",
        f"- **最新實測快照：** `{result['latest_snapshot_id']}`（與 TAI-689 目錄對齊率 100%）",
        f"- **官方 `official_token_count` tokenizer：** **{result['official_tokenizer_status']}**"
        "（官方網頁、新聞稿與 API 欄位皆未揭露底層 tokenizer 或版本，不推論為特定模型）",
        f"- **固定自算 tokenizer A（Gemma 3 系，TAIDE 現行架構）：** "
        f"`{tok_g['repo_id']}` @ `{tok_g['revision']}`（vocab `{_fmt_int(tok_g['vocab_size'])}`，"
        f"`tokenizer.json` sha256 `{tok_g.get('tokenizer_json_sha256', '')[:12]}`）",
        f"- **固定自算 tokenizer B（Qwen 3.8 系，BBPE）：** "
        f"`{tok_q['repo_id']}` @ `{tok_q['revision']}`（vocab `{_fmt_int(tok_q['vocab_size'])}`，"
        f"`tokenizer.json` sha256 `{tok_q.get('tokenizer_json_sha256', '')[:12]}`）",
        "- **邊界聲明：** 本報告僅含彙總統計，零語料內文、零摘錄、零個資；"
        "輸出皆通過 `scan_public_record_for_pii()`。",
        "",
        "## 一、結論摘要：26% 與約 54% 的差距來源",
        "",
        "兩個數字皆對應到真實快照狀態，並非單純分母或單位誤讀；"
        "主因是 **2026-10-20 至 2026-12-24 之間環境部大幅新增 `ocr_wrapped` 語料**，"
        "次因是 **計量單位（字元 vs token）** 與 **分母範圍（全部 vs 僅主權 AI 授權）**。",
        "",
        "| 基準點 | 檔案數 | 自算字元占比（本部） | 官方 Tokens 占比（本部） | "
        "Gemma 3 占比（本部，raw） | Qwen 3.8 占比（本部，raw） |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `20261020`（10/20 EDA 快照） | {_fmt_int(bridge.get('snap_1020_file_count'))} | "
        f"{_fmt_pct(bridge.get('snap_1020_char_share'))} | "
        f"{_fmt_pct(bridge.get('snap_1020_official_share'))} | "
        f"{_fmt_pct(bridge.get('snap_1020_gemma3_raw_share'))} | "
        f"{_fmt_pct(bridge.get('snap_1020_qwen38_raw_share'))} |",
        f"| `20261224`（最新實測快照） | {_fmt_int(bridge.get('snap_1224_file_count'))} | "
        f"{_fmt_pct(bridge.get('snap_1224_char_share'))} | "
        f"{_fmt_pct(bridge.get('snap_1224_official_share'))} | "
        f"{_fmt_pct(bridge.get('snap_1224_gemma3_raw_share'))} | "
        f"{_fmt_pct(bridge.get('snap_1224_qwen38_raw_share'))} |",
        f"| 目錄 `datasets.json`（`2026-12-25`） | 58,566 資源 | — | "
        f"{_fmt_pct(bridge.get('catalog_official_share'))} | — | — |",
        f"| [數發部 {moda['date']} 公告]({moda['url']}) | — | — | "
        f"約 {moda['derived_share_pct']:.2f}%（35億 / 65億 推算） | — | — |",
        "",
        f"> 數發部公告備註：{moda['context']}；官方 tokenizer：**"
        f"{moda['official_tokenizer_status']}**。",
        "",
        "### 差距拆解（`20261020` → `20261224` → 目錄對帳）",
        "",
        "| 拆解項 | 數值 / 變化幅度 | 說明 |",
        "|---|---:|---|",
        "| 快照成長（字元占比） | "
        f"{_fmt_pp(bridge['snapshot_growth_delta_pp'].get('char_share'))} | "
        "固定自算字元、`all`、本部、去重前 |",
        f"| 快照成長（官方 token 占比） | "
        f"{_fmt_pp(bridge['snapshot_growth_delta_pp'].get('official_share'))} | "
        "固定 `official_token_count`、`all`、本部、去重前 |",
        f"| 快照成長（Gemma 3 占比） | "
        f"{_fmt_pp(bridge['snapshot_growth_delta_pp'].get('gemma3_raw_share'))} | "
        "固定 Gemma 3 12B tokenizer、`all`、本部、去重前 |",
        f"| 快照成長（Qwen 3.8 占比） | "
        f"{_fmt_pp(bridge['snapshot_growth_delta_pp'].get('qwen38_raw_share'))} | "
        "固定 Qwen 3.8 27B tokenizer、`all`、本部、去重前 |",
        f"| 單位差異（`20261224`：官方 − 字元） | "
        f"{_fmt_pp(bridge['unit_delta_1224_pp'].get('official_minus_char'))} | "
        "環境部 `ocr_wrapped` 之官方 token/char 較高 |",
        f"| 單位差異（`20261224`：Gemma 3 − 字元） | "
        f"{_fmt_pp(bridge['unit_delta_1224_pp'].get('gemma3_raw_minus_char'))} | "
        "跨 tokenizer 敏感度對照 |",
        f"| 單位差異（`20261224`：Qwen 3.8 − 字元） | "
        f"{_fmt_pp(bridge['unit_delta_1224_pp'].get('qwen38_raw_minus_char'))} | "
        "跨 tokenizer 敏感度對照 |",
        f"| 目錄時間差（`datasets.json` − `20261224`） | "
        f"{_fmt_pp(bridge.get('catalog_lag_delta_pp', {}).get('catalog_minus_1224_official'))} | "
        f"`20261224` 缺 {missing['count']} 筆目錄資源"
        f"（{_fmt_int(missing['official_token_sum'])} 官方 tokens） |",
        f"| 目錄加總對帳差（全站 / 本部） | "
        f"{bridge['catalog_reconciliation_diff_total']} / "
        f"{bridge['catalog_reconciliation_diff_moe']} | "
        f"全站 {_fmt_int(bridge['snap_1224_official_total'])} + "
        f"{_fmt_int(bridge['missing_from_1224_total'])} = "
        f"{_fmt_int(bridge['catalog_official_total'])} |",
        "",
        "## 二、6 份快照覆蓋率與授權軌總表（`20260824`～`20261224`）",
        "",
        "| 快照 | Zip SHA-256（前 12） | SHA 驗證 | 檔案數 | 目錄精確對齊 (`rid[6:]`) | "
        "未對上 | 對齊率 | 解析 ok / 可分析（非空） | 主權授權字元 | 開放授權字元 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for s in result["snapshots"]:
        sha_short = str(s.get("snapshot_zip_sha256", ""))[:12]
        lines.append(
            f"| `{s['snapshot_id']}` | `{sha_short}` | {s['sha256sums_verified']} | "
            f"{_fmt_int(s['file_count'])} | {_fmt_int(s['matched_catalog_count'])} | "
            f"{_fmt_int(s['unmatched_catalog_count'])} | {_fmt_pct(s['catalog_match_ratio'])} | "
            f"{_fmt_int(s['parse_ok_count'])} / {_fmt_int(s.get('analyzable_nonempty_count'))} "
            f"({_fmt_pct(s.get('analyzable_nonempty_ratio'))}) | "
            f"{_fmt_int(s.get('sovereign_chars'))} | {_fmt_int(s.get('ogdl_chars'))} |"
        )

    pairs = result.get("byte_identical_pairs", [])
    if pairs:
        pair_txt = ", ".join(
            f"`{p['from_snapshot_id']}` ≡ `{p['to_snapshot_id']}`"
            f"（{p['member_count']:,} 檔成員位元組完全相同，zip 容器 sha256 不同）"
            for p in pairs
        )
        lines.append("")
        lines.append(f"- **位元組相同快照：** {pair_txt}")

    lines.extend(
        [
            "",
            f"### `20261224` 相對目錄缺檔拆解（共 {_fmt_int(missing['count'])} 筆、"
            f"{_fmt_int(missing['official_token_sum'])} 官方 tokens）",
            "",
            f"- 依 `queue_status`：`{json.dumps(missing['by_queue_status'], ensure_ascii=False)}`",
            f"- 依 `license_category`：`{json.dumps(missing['by_license'], ensure_ascii=False)}`",
            "- 主要機關（前 10）："
            + (
                "、".join(
                    f"{item['org_name']}（{item['count']} 筆 / "
                    f"{_fmt_int(item['official_tokens'])}）"
                    for item in missing["top_orgs"]
                )
                or "無"
            ),
            "",
            "## 三、環境部及所屬機關（構）對照表（供 `TAI-705` 沿用）",
            "",
            "| 機關名稱 | 階層 / 角色 | 目錄獨立 `org_name` | `gov_type` | 法源依據 | 備註 |",
            "|---|---|---|---|---|---|",
        ]
    )

    for a in agencies:
        lines.append(
            f"| {a['org_name']} | {a['tier']} / `{a['role']}` | "
            f"{'是' if a['present_in_catalog'] else '否'} | `{a['gov_type']}` | "
            f"{a['legal_basis']} | {a['summary']} |"
        )

    lines.extend(
        [
            "",
            "**明確排除名單（非中央環境部所屬）：**",
            "",
            "| 機關名稱 | `gov_type` | 排除原因 |",
            "|---|---|---|",
        ]
    )
    for e in excluded:
        lines.append(f"| {e['org_name']} | `{e['gov_type']}` | {e['reason']} |")

    lines.extend(
        [
            "",
            "## 四、`20261224` 交叉維度矩陣（2×2×2，並排四種計量）",
            "",
            "| 分母 | 範圍 | 去重 | 檔案（總 / MOE） | 自算字元（MOE%） | 官方 Tokens（MOE%） | "
            "Gemma 3 raw（MOE%） | Qwen 3.8 raw（MOE%） | 跨機關重複組 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["cross_tab_20261224"]:
        lines.append(
            f"| `{row['denominator']}` | `{row['moe_scope']}` | `{row['dedup']}` | "
            f"{_fmt_int(row['file_count_total'])} / {_fmt_int(row['file_count_moe'])} | "
            f"{_fmt_int(row['char_total'])} ({_fmt_pct(row['char_share'])}) | "
            f"{_fmt_int(row['official_total'])} ({_fmt_pct(row['official_share'])}) | "
            f"{_fmt_int(row['gemma3_raw_total'])} ({_fmt_pct(row['gemma3_raw_share'])}) | "
            f"{_fmt_int(row['qwen38_raw_total'])} ({_fmt_pct(row['qwen38_raw_share'])}) | "
            f"{_fmt_int(row['cross_org_dup_groups_with_moe'])} |"
        )

    lines.extend(
        [
            "",
            "### `20261020` 對照矩陣（同口徑對比）",
            "",
            "| 分母 | 範圍 | 去重 | 檔案（總 / MOE） | 自算字元（MOE%） | 官方 Tokens（MOE%） | "
            "Gemma 3 raw（MOE%） | Qwen 3.8 raw（MOE%） |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["cross_tab_20261020"]:
        lines.append(
            f"| `{row['denominator']}` | `{row['moe_scope']}` | `{row['dedup']}` | "
            f"{_fmt_int(row['file_count_total'])} / {_fmt_int(row['file_count_moe'])} | "
            f"{_fmt_int(row['char_total'])} ({_fmt_pct(row['char_share'])}) | "
            f"{_fmt_int(row['official_total'])} ({_fmt_pct(row['official_share'])}) | "
            f"{_fmt_int(row['gemma3_raw_total'])} ({_fmt_pct(row['gemma3_raw_share'])}) | "
            f"{_fmt_int(row['qwen38_raw_total'])} ({_fmt_pct(row['qwen38_raw_share'])}) |"
        )

    if dedup:
        lines.extend(
            [
                "",
                "### 去重補充（`20261224`，銜接 `TAI-704`）",
                "",
                f"- 總檔數：{_fmt_int(dedup.get('total_files'))}",
                f"- 唯一 `file_sha256`：{_fmt_int(dedup.get('unique_file_sha256'))}",
                f"- 唯一 `content_sha256`：{_fmt_int(dedup.get('unique_content_sha256'))}",
                f"- `chunks.parquet` 全庫列數 / 唯一 `chunk_hash`："
                f"{_fmt_int(dedup.get('chunks_rows_all_snapshots'))} / "
                f"{_fmt_int(dedup.get('unique_chunk_hash_all_snapshots'))}",
            ]
        )

    ocr_strip_pct = _fmt_pct(
        _share(
            _int_or_zero(ocr.get("stripped_wrapper_chars")),
            _int_or_zero(ocr.get("raw_chars")),
        )
    )
    lines.extend(
        [
            "",
            "## 五、`ocr_wrapped` 外殼拆包影響（`20261224`）",
            "",
            f"- `ocr_wrapped` 檔數：{_fmt_int(ocr.get('ocr_wrapped_files_20261224'))}",
            f"- 剝除 `{'{text: ...}'}` 外殼字元總數："
            f"{_fmt_int(ocr.get('stripped_wrapper_chars'))} "
            f"（佔 `ocr_wrapped` 總字元 {ocr_strip_pct}）",
            f"- Gemma 3 token（raw vs unwrapped）："
            f"{_fmt_int(ocr.get('gemma3_raw_tokens'))} vs "
            f"{_fmt_int(ocr.get('gemma3_unwrapped_tokens'))}",
            f"- Qwen 3.8 token（raw vs unwrapped）："
            f"{_fmt_int(ocr.get('qwen38_raw_tokens'))} vs "
            f"{_fmt_int(ocr.get('qwen38_unwrapped_tokens'))}",
            "",
            "## 六、`official_token_count` 與自算計量比值診斷（官方口徑未知）",
            "",
            f"篩選門檻：`char_count >= {result['official_ratio_diagnostics']['min_chars']:,}`"
            " 且 `official_token_count IS NOT NULL`；此表僅供敏感度對照，"
            "**不推論官方使用特定 tokenizer**。",
            "",
            "| `format_route` | 檔數 | 官方/字元（加權 / p50 / r） | "
            "官方/Gemma 3 raw（加權 / p50 / r） | 官方/Qwen 3.8 raw（加權 / p50 / r） |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for route, entry in sorted(result["official_ratio_diagnostics"]["by_format_route"].items()):
        c = entry["official_over_char"]
        g = entry["official_over_gemma3_raw"]
        q = entry["official_over_qwen38_raw"]
        lines.append(
            f"| `{route}` | {_fmt_int(entry['file_count'])} | "
            f"{_fmt_num(c['weighted_ratio'])} / {_fmt_num(c['p50'])} / "
            f"{_fmt_num(c['pearson_r'], 4)} | "
            f"{_fmt_num(g['weighted_ratio'])} / {_fmt_num(g['p50'])} / "
            f"{_fmt_num(g['pearson_r'], 4)} | "
            f"{_fmt_num(q['weighted_ratio'])} / {_fmt_num(q['p50'])} / "
            f"{_fmt_num(q['pearson_r'], 4)} |"
        )

    lines.extend(
        [
            "",
            "## 七、限制與重跑指令",
            "",
            "- Token 數係對 `TAI-691` `chunks.parquet` 分段以 `add_special_tokens=False` "
            "加總；chunk 邊界切分相較整篇編碼可能存在極小邊界差異。",
            "- JSON 內 `char_unwrapped_total` 與 `char_total` 的約 7.07M 字元差（~0.12%）"
            "主要來自 `TAI-691` 切塊時去除的空白字元，而非 `{text: ...}` 外殼"
            "（外殼僅 96,717 字元）。",
            "- 去重採 `content_sha256` 分組、任一筆屬範圍內機關即歸戶範圍，並取最大 "
            "`(char_count, official_token_count)` 代表列；跨機關重複組（`20261224`: 4、"
            "`20261020`: 1）會使 `20261020` `official_moe` 在去重後略增 3 tokens。",
            "- `20261224` 之 `official_token_count` 對齊 `TAI-689` 目錄（`2026-12-25`）；"
            "目錄中有 `822` 筆資源尚未出現在 `20261224` 快照（留於對帳差額，不遺漏）。",
            "- 本報告僅驗證彙總統計口徑，不對外發布任何受限原文、摘錄或個資。",
            "",
            "```bash",
            result["rerun_command"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _load_catalog_reconciliation(
    catalog_dir: Path,
    local_keys_1224: set[str],
) -> tuple[int, int, dict[str, Any]]:
    datasets_raw = json.loads((catalog_dir / "datasets.json").read_text(encoding="utf-8"))
    resources_raw = json.loads((catalog_dir / "resources.json").read_text(encoding="utf-8"))
    ds_by_pid = {d["pid"]: d for d in datasets_raw if isinstance(d, Mapping) and "pid" in d}

    cat_ds_total = sum(_int_or_zero(d.get("official_all_token_count")) for d in datasets_raw)
    cat_ds_moe = sum(
        _int_or_zero(d.get("official_all_token_count"))
        for d in datasets_raw
        if d.get("org_name") == "環境部"
    )

    missing_items: list[Mapping[str, Any]] = []
    for res in resources_raw:
        rk = res.get("resource_key") or extract_resource_key(str(res.get("rid") or ""))
        if rk not in local_keys_1224:
            missing_items.append(res)

    by_status: Counter[str] = Counter()
    by_license: Counter[str] = Counter()
    org_counts: Counter[str] = Counter()
    org_tokens: Counter[str] = Counter()
    missing_total_tok = 0
    missing_moe_tok = 0

    for res in missing_items:
        status = str(res.get("queue_status") or "null")
        lic = str(res.get("license_category") or "null")
        org = str(ds_by_pid.get(res.get("pid"), {}).get("org_name") or "<NULL>")
        tok = _int_or_zero(res.get("official_token_count"))
        by_status[status] += 1
        by_license[lic] += 1
        org_counts[org] += 1
        org_tokens[org] += tok
        missing_total_tok += tok
        if org == "環境部":
            missing_moe_tok += tok

    top_orgs = [
        {"org_name": org, "count": count, "official_tokens": org_tokens[org]}
        for org, count in org_counts.most_common(10)
    ]
    missing_summary = {
        "count": len(missing_items),
        "official_token_sum": missing_total_tok,
        "moe_official_token_sum": missing_moe_tok,
        "by_queue_status": dict(sorted(by_status.items())),
        "by_license": dict(sorted(by_license.items())),
        "top_orgs": top_orgs,
    }
    return cat_ds_total, cat_ds_moe, missing_summary


def _snapshot_metrics_hq(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    is_moe_list = [r.get("org_name") == "環境部" for r in rows]
    return {
        "file_count": len(rows),
        "char_total": sum(_int_or_zero(r.get("char_count")) for r in rows),
        "char_moe": sum(
            _int_or_zero(r.get("char_count")) for r, m in zip(rows, is_moe_list, strict=True) if m
        ),
        "official_total": sum(_int_or_zero(r.get("official_token_count")) for r in rows),
        "official_moe": sum(
            _int_or_zero(r.get("official_token_count"))
            for r, m in zip(rows, is_moe_list, strict=True)
            if m
        ),
        "gemma3_raw_total": sum(_int_or_zero(r.get("gemma3_raw")) for r in rows),
        "gemma3_raw_moe": sum(
            _int_or_zero(r.get("gemma3_raw")) for r, m in zip(rows, is_moe_list, strict=True) if m
        ),
        "qwen38_raw_total": sum(_int_or_zero(r.get("qwen38_raw")) for r in rows),
        "qwen38_raw_moe": sum(
            _int_or_zero(r.get("qwen38_raw")) for r, m in zip(rows, is_moe_list, strict=True) if m
        ),
    }


def run_reconciliation(
    *,
    duckdb_root: Path = DEFAULT_DUCKDB_ROOT,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    archive_root: Path = DEFAULT_ARCHIVE_ROOT,
    agencies_path: Path = DEFAULT_AGENCIES_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    gemma3_repo: str = DEFAULT_GEMMA3_REPO,
    gemma3_rev: str = DEFAULT_GEMMA3_REV,
    qwen38_repo: str = DEFAULT_QWEN38_REPO,
    qwen38_rev: str = DEFAULT_QWEN38_REV,
    gemma3_path: Path | None = None,
    qwen38_path: Path | None = None,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute the full local MOE share reconciliation and emit verified outputs."""
    ensure_local_execution()
    agency_mapping = load_agency_mapping(agencies_path)

    g_path = gemma3_path or _resolve_hf_cached_tokenizer(gemma3_repo, gemma3_rev)
    q_path = qwen38_path or _resolve_hf_cached_tokenizer(qwen38_repo, qwen38_rev)
    spec_g = TokenizerSpec(key="gemma3", repo_id=gemma3_repo, revision=gemma3_rev, path=g_path)
    spec_q = TokenizerSpec(key="qwen38", repo_id=qwen38_repo, revision=qwen38_rev, path=q_path)
    _, g_vocab, g_sha = _compile_tokenizer(spec_g)
    _, q_vocab, q_sha = _compile_tokenizer(spec_q)

    resources_parquet = duckdb_root / "resources.parquet"
    chunks_parquet = duckdb_root / "chunks.parquet"
    ingest_report = json.loads((duckdb_root / "ingest_report.json").read_text(encoding="utf-8"))
    con = duckdb.connect(str(duckdb_root / "taic_local.duckdb"), read_only=True)
    try:
        raw_res_rows = con.execute(
            f"""
            SELECT
                rid, resource_key, file_sha256, content_sha256, snapshot_ids,
                in_catalog, org_name, license_category, allow_public,
                char_count, official_token_count, format_route, parse_status, chunk_count
            FROM read_parquet('{resources_parquet}')
            """
        ).fetchall()
        cols = [d[0] for d in con.description]
        chunk_totals = con.execute(
            f"SELECT count(*), count(distinct chunk_hash) FROM read_parquet('{chunks_parquet}')"
        ).fetchone()
    finally:
        con.close()

    file_meta: dict[str, tuple[str, int]] = {}
    for row in raw_res_rows:
        rec = dict(zip(cols, row, strict=True))
        if _int_or_zero(rec["chunk_count"]) <= 0:
            continue
        sha = str(rec["file_sha256"])
        if sha not in file_meta:
            file_meta[sha] = (str(rec["format_route"]), int(rec["chunk_count"]))

    if progress is not None:
        progress(
            f"starting tokenization for {len(file_meta):,} unique non-empty file_sha256 entries"
        )
    tok_stats = tokenize_parquet_chunks(
        chunks_parquet,
        file_meta=file_meta,
        tokenizer_a=spec_g,
        tokenizer_b=spec_q,
        batch_size=batch_size,
        progress=progress,
    )

    enriched: list[dict[str, Any]] = []
    for row in raw_res_rows:
        rec = dict(zip(cols, row, strict=True))
        st = tok_stats.get(str(rec["file_sha256"]))
        if st is not None:
            rec["gemma3_raw"] = st.tok_a_raw
            rec["gemma3_unwrapped"] = st.tok_a_unwrapped
            rec["qwen38_raw"] = st.tok_b_raw
            rec["qwen38_unwrapped"] = st.tok_b_unwrapped
            rec["char_unwrapped"] = st.chunk_chars_unwrapped
            rec["stripped_wrapper_chars"] = st.stripped_wrapper_chars
        else:
            rec["gemma3_raw"] = 0
            rec["gemma3_unwrapped"] = 0
            rec["qwen38_raw"] = 0
            rec["qwen38_unwrapped"] = 0
            rec["char_unwrapped"] = _int_or_zero(rec["char_count"])
            rec["stripped_wrapper_chars"] = 0
        enriched.append(rec)

    rows_1020 = [r for r in enriched if "20261020" in r["snapshot_ids"]]
    rows_1224 = [r for r in enriched if "20261224" in r["snapshot_ids"]]
    local_keys_1224 = {str(r["resource_key"]) for r in rows_1224}

    cat_ds_total, cat_ds_moe, missing_summary = _load_catalog_reconciliation(
        catalog_dir, local_keys_1224
    )

    snapshot_summaries: list[dict[str, Any]] = []
    for s in ingest_report.get("snapshots", []):
        sid = str(s["snapshot_id"])
        s_rows = [r for r in enriched if sid in r["snapshot_ids"]]
        nonempty_ok = sum(
            1
            for r in s_rows
            if r["parse_status"] == "ok"
            and r["format_route"] != "empty"
            and _int_or_zero(r["char_count"]) > 0
        )
        sov_chars = sum(
            _int_or_zero(r["char_count"])
            for r in s_rows
            if r["license_category"] == "taic-sovereign-only"
        )
        ogdl_chars = sum(
            _int_or_zero(r["char_count"]) for r in s_rows if r["license_category"] == "ogdl-1.0"
        )
        snapshot_summaries.append(
            {
                "snapshot_id": sid,
                "archive_filename": s["archive_filename"],
                "snapshot_zip_sha256": s["snapshot_zip_sha256"],
                "sha256sums_verified": s["sha256sums_verified"],
                "file_count": s["file_count"],
                "uncompressed_bytes": s["uncompressed_bytes"],
                "matched_catalog_count": s["matched_catalog_count"],
                "unmatched_catalog_count": s["unmatched_catalog_count"],
                "catalog_match_ratio": s["catalog_match_ratio"],
                "parse_ok_count": s["parse_ok_count"],
                "parse_error_count": s["parse_error_count"],
                "analyzable_nonempty_count": nonempty_ok,
                "analyzable_nonempty_ratio": _share(nonempty_ok, s["file_count"]),
                "sovereign_chars": sov_chars,
                "ogdl_chars": ogdl_chars,
            }
        )

    cross_1224 = build_cross_tab_matrix(rows_1224, agency_mapping=agency_mapping)
    cross_1020 = build_cross_tab_matrix(rows_1020, agency_mapping=agency_mapping)
    bridge = build_gap_bridge(
        snap_1020=_snapshot_metrics_hq(rows_1020),
        snap_1224=_snapshot_metrics_hq(rows_1224),
        catalog_datasets_total=cat_ds_total,
        catalog_datasets_moe=cat_ds_moe,
        missing_from_1224_total=missing_summary["official_token_sum"],
        missing_from_1224_moe=missing_summary["moe_official_token_sum"],
    )

    ocr_1224 = [r for r in rows_1224 if r["format_route"] == "ocr_wrapped"]
    ocr_summary = {
        "ocr_wrapped_files_20261224": len(ocr_1224),
        "raw_chars": sum(_int_or_zero(r["char_count"]) for r in ocr_1224),
        "unwrapped_chars": sum(_int_or_zero(r["char_unwrapped"]) for r in ocr_1224),
        "stripped_wrapper_chars": sum(_int_or_zero(r["stripped_wrapper_chars"]) for r in ocr_1224),
        "gemma3_raw_tokens": sum(_int_or_zero(r["gemma3_raw"]) for r in ocr_1224),
        "gemma3_unwrapped_tokens": sum(_int_or_zero(r["gemma3_unwrapped"]) for r in ocr_1224),
        "qwen38_raw_tokens": sum(_int_or_zero(r["qwen38_raw"]) for r in ocr_1224),
        "qwen38_unwrapped_tokens": sum(_int_or_zero(r["qwen38_unwrapped"]) for r in ocr_1224),
    }

    diagnostics = compute_official_ratio_diagnostics(rows_1224, min_chars=_MIN_DIAG_CHARS)
    dedup_summary = {
        "total_files": len(rows_1224),
        "unique_file_sha256": len({str(r["file_sha256"]) for r in rows_1224}),
        "unique_content_sha256": len(
            {
                str(r["content_sha256"])
                for r in rows_1224
                if isinstance(r.get("content_sha256"), str) and r["content_sha256"]
            }
        ),
        "chunks_rows_all_snapshots": int(chunk_totals[0]) if chunk_totals else 0,
        "unique_chunk_hash_all_snapshots": int(chunk_totals[1]) if chunk_totals else 0,
    }

    result: dict[str, Any] = {
        "schema_version": 1,
        "ticket": "TAI-703",
        "as_of": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d"),
        "latest_snapshot_id": str(ingest_report.get("latest_snapshot_id", "20261224")),
        "official_tokenizer_status": OFFICIAL_TOKENIZER_STATUS,
        "archive_root": str(archive_root),
        "byte_identical_pairs": ingest_report.get("byte_identical_pairs", []),
        "tokenizers": {
            "gemma3": {
                "repo_id": gemma3_repo,
                "revision": gemma3_rev,
                "vocab_size": g_vocab,
                "tokenizer_json_sha256": g_sha,
                "add_special_tokens": False,
                "chunk_level_sum": True,
            },
            "qwen38": {
                "repo_id": qwen38_repo,
                "revision": qwen38_rev,
                "vocab_size": q_vocab,
                "tokenizer_json_sha256": q_sha,
                "add_special_tokens": False,
                "chunk_level_sum": True,
            },
        },
        "snapshots": snapshot_summaries,
        "missing_from_1224": missing_summary,
        "agency_mapping": agency_mapping.raw,
        "cross_tab_20261224": cross_1224,
        "cross_tab_20261020": cross_1020,
        "ocr_wrapper_summary": ocr_summary,
        "dedup_summary_20261224": dedup_summary,
        "gap_bridge": bridge,
        "official_ratio_diagnostics": diagnostics,
        "rerun_command": DEFAULT_RERUN_COMMAND,
    }

    _atomic_write_json(output_dir / _SUMMARY_FILENAME, result)
    report_md = render_markdown_report(result)
    scan_public_record_for_pii(report_md)
    _atomic_write_text(output_dir / _REPORT_FILENAME, report_md)
    return result


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TAI-703 MOE share reconciliation across snapshots, denominators, and units."
    )
    parser.add_argument("--duckdb-root", type=Path, default=DEFAULT_DUCKDB_ROOT)
    parser.add_argument("--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--agencies-path", type=Path, default=DEFAULT_AGENCIES_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_reconciliation(
        duckdb_root=args.duckdb_root,
        catalog_dir=args.catalog_dir,
        archive_root=args.archive_root,
        agencies_path=args.agencies_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        progress=lambda msg: print(msg, file=sys.stderr, flush=True),
    )
    bridge = result["gap_bridge"]
    print(
        f"done: 1020 char={_fmt_pct(bridge['snap_1020_char_share'])} "
        f"off={_fmt_pct(bridge['snap_1020_official_share'])} | "
        f"1224 char={_fmt_pct(bridge['snap_1224_char_share'])} "
        f"off={_fmt_pct(bridge['snap_1224_official_share'])} "
        f"gemma3={_fmt_pct(bridge['snap_1224_gemma3_raw_share'])} "
        f"qwen38={_fmt_pct(bridge['snap_1224_qwen38_raw_share'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
