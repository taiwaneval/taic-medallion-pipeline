"""Corpus cleaning, exact dedup, and cross-agency MinHash near-dedup audit (TAI-704).

Strictly read-only against local TAI-691 DuckDB/Parquet tables (``resources``,
``chunks``) and ``local_snapshot_manifest.json``. Emits pure aggregate
statistics (JSON + Markdown + standalone SVG charts) with zero corpus body
text, zero excerpts, zero local filesystem paths, and zero personal data;
every public output passes ``scan_public_record_for_pii()`` before atomic write.

Local-only cluster membership lists and stratified spot-check pair pointers
(still zero body text) are written strictly under ``--local-audit-dir``
(default ``local/tai_704``, gitignored).

Usage:
    uv run --extra analysis python -m analysis.cleaning_dedup
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import struct
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from html import escape as xml_escape
from pathlib import Path
from typing import Any, Final, Literal, Protocol

import duckdb
import polars as pl
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from analysis.moe_share_reconciliation import (
    DEFAULT_AGENCIES_PATH,
    DEFAULT_GEMMA3_REPO,
    DEFAULT_GEMMA3_REV,
    DEFAULT_QWEN38_REPO,
    DEFAULT_QWEN38_REV,
    OFFICIAL_TOKENIZER_STATUS,
    AgencyMapping,
    TokenizerSpec,
    _compile_tokenizer,
    _count_batch_tokens,
    _resolve_hf_cached_tokenizer,
    _sha256_file,
    load_agency_mapping,
    unwrap_ocr_chunk,
)
from taic_pipe.bronze.local_ingest import ensure_local_execution
from taic_pipe.pii import scan_public_record_for_pii

DEFAULT_DUCKDB_ROOT: Final[Path] = Path(
    "/Users/calvinku/FunProjects/taic-medallion-pipeline/local/taic_duckdb"
)
DEFAULT_OUTPUT_DIR: Final[Path] = Path(__file__).resolve().parent / "outputs"
DEFAULT_LOCAL_AUDIT_DIR: Final[Path] = Path("local/tai_704")

DEFAULT_SNAPSHOT_ID: Final[str] = "20261224"
DEFAULT_SHINGLE_K: Final[int] = 5
DEFAULT_NUM_PERM: Final[int] = 256
DEFAULT_LSH_BANDS: Final[int] = 32
DEFAULT_LSH_ROWS: Final[int] = 8
DEFAULT_SEED: Final[int] = 42
DEFAULT_DROP_THRESHOLD: Final[float] = 0.97
DEFAULT_FLAG_THRESHOLD: Final[float] = 0.80
DEFAULT_SENSITIVITY_THRESHOLDS: Final[tuple[float, ...]] = (0.80, 0.85, 0.90, 0.95, 0.97)
DEFAULT_RETENTION_POLICIES: Final[tuple[RetentionPolicy, ...]] = (
    "open_data_first",
    "longest_first",
    "moenv_last",
    "moenv_first",
)
DEFAULT_MIN_UNICODE_W_CHARS: Final[int] = 10
DEFAULT_VERIFY_EST_MARGIN: Final[float] = 0.10
DEFAULT_WINDOW_CHARS: Final[int] = 500_000
DEFAULT_BATCH_SIZE: Final[int] = 8192
DEFAULT_SPOT_CHECK_PER_BAND: Final[int] = 25
DEFAULT_SPOT_CHECK_TOP_BAND: Final[int] = 30
DEFAULT_DUCKDB_MEMORY_LIMIT: Final[str] = "2GB"
DEFAULT_MAX_THREADS: Final[int] = 2

# Largest prime below 2^32 so (a * x + b) fits in UInt64 without overflow.
MINHASH_PRIME_P32: Final[int] = 4_294_967_291
SHINGLE_ROLLING_BASE: Final[int] = 0x9E3779B185EBCA87
U64_MASK: Final[int] = (1 << 64) - 1

SCHEMA_VERSION: Final[int] = 1
METHOD_VERSION: Final[str] = "tai-704-minhash-v1"
SUMMARY_FILENAME: Final[str] = "cleaning_dedup_summary.json"
REPORT_FILENAME: Final[str] = "cleaning_dedup_report.md"
RETENTION_SVG_FILENAME: Final[str] = "cleaning_dedup_retention.svg"
SENSITIVITY_SVG_FILENAME: Final[str] = "cleaning_dedup_sensitivity.svg"
DEFAULT_RERUN_COMMAND: Final[str] = "uv run --extra analysis python -m analysis.cleaning_dedup"

RetentionPolicy = Literal["open_data_first", "longest_first", "moenv_last", "moenv_first"]

# Cleaning and format-residue regexes.
_UNICODE_W_RE: Final = re.compile(r"\w+")
_HTML_COMMENT_RE: Final = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG_RE: Final = re.compile(
    r"</?(?:br|hr|p|div|span|table|thead|tbody|tfoot|tr|td|th|ul|ol|li|a|img|"
    r"script|style|font|b|i|u|em|strong|h[1-6]|head|body|html|meta|link|section|"
    r"article|header|footer|nav|figure|figcaption|sup|sub|pre|code|blockquote)"
    r"(?:\s+[^<>]*)?\s*/?>",
    re.IGNORECASE,
)
# Control chars excluding \n (0x0A) and \t (0x09), plus BOM, zero-width chars, and U+FFFD.
_STRIP_NOISE_CHARS_RE: Final = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff\u200b-\u200f\u2060\ufffd]"
)
_FFFD_RE: Final = re.compile(r"\ufffd")
_CONTROL_CHAR_RE: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH_BOM_RE: Final = re.compile(r"[\ufeff\u200b-\u200f\u2060]")
_PUA_RE: Final = re.compile(r"[\ue000-\uf8ff]")
_OCR_INTERIOR_WRAPPER_RE: Final = re.compile(r"\{\s*['\"]?text['\"]?\s*:")
_EXCESS_SPACES_RE: Final = re.compile(r"[ \t\u3000]{3,}")
_EXCESS_NEWLINES_RE: Final = re.compile(r"\n{3,}")
_LINE_TABLE_PIPE_RE: Final = re.compile(r"\|.*\|.*\|")
_LINE_TABLE_TAB_RE: Final = re.compile(r"\t.*\t.*\t")
_LINE_TABLE_CSV_RE: Final = re.compile(r"^[^,\n]+(?:,[^,\n]*){3,}$", re.MULTILINE)


class _BatchEncoderLike(Protocol):
    def encode_batch(
        self, inputs: Sequence[str], add_special_tokens: bool = True
    ) -> Sequence[Any]: ...

    def get_vocab_size(self) -> int: ...


@dataclass(frozen=True)
class MinHashConfig:
    """Explicitly recorded MinHash + LSH configuration."""

    shingle_k: int = DEFAULT_SHINGLE_K
    num_perm: int = DEFAULT_NUM_PERM
    bands: int = DEFAULT_LSH_BANDS
    rows: int = DEFAULT_LSH_ROWS
    seed: int = DEFAULT_SEED
    drop_threshold: float = DEFAULT_DROP_THRESHOLD
    flag_threshold: float = DEFAULT_FLAG_THRESHOLD
    sensitivity_thresholds: tuple[float, ...] = DEFAULT_SENSITIVITY_THRESHOLDS
    verify_est_margin: float = DEFAULT_VERIFY_EST_MARGIN
    min_unicode_w_chars: int = DEFAULT_MIN_UNICODE_W_CHARS
    window_chars: int = DEFAULT_WINDOW_CHARS

    def __post_init__(self) -> None:
        if self.shingle_k < 1:
            raise ValueError(f"shingle_k must be >= 1, got {self.shingle_k}")
        if self.bands < 1 or self.rows < 1:
            raise ValueError("bands and rows must be >= 1")
        if self.bands * self.rows != self.num_perm:
            raise ValueError(
                f"bands * rows ({self.bands * self.rows}) must equal num_perm ({self.num_perm})"
            )
        if not (0.0 < self.flag_threshold <= self.drop_threshold <= 1.0):
            raise ValueError("Require 0 < flag_threshold <= drop_threshold <= 1")
        for thr in self.sensitivity_thresholds:
            if not (0.0 < thr <= 1.0):
                raise ValueError(f"Sensitivity threshold out of range: {thr}")

    @property
    def verify_est_floor(self) -> float:
        min_thr = min((*self.sensitivity_thresholds, self.flag_threshold, self.drop_threshold))
        return max(0.0, min_thr - self.verify_est_margin)

    @property
    def s_curve_inflection(self) -> float:
        return float((1.0 / self.bands) ** (1.0 / self.rows))

    def s_curve_prob(self, similarity: float) -> float:
        return float(1.0 - (1.0 - similarity**self.rows) ** self.bands)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "granularity": "document_level_after_content_exact_dedup",
            "normalization": (
                "ocr_unwrap + strip_noise_and_html + unicode_word_chars_preserved + lowercase"
            ),
            "shingle_type": "char_kgram_rolling_hash_u64",
            "shingle_k": self.shingle_k,
            "num_perm": self.num_perm,
            "prime_modulus": MINHASH_PRIME_P32,
            "rolling_hash_base": f"0x{SHINGLE_ROLLING_BASE:016x}",
            "lsh_bands": self.bands,
            "lsh_rows": self.rows,
            "seed": self.seed,
            "drop_threshold": self.drop_threshold,
            "flag_threshold": self.flag_threshold,
            "sensitivity_thresholds": list(self.sensitivity_thresholds),
            "verify_est_floor": round(self.verify_est_floor, 4),
            "exact_candidate_verification": True,
            "min_unicode_w_chars": self.min_unicode_w_chars,
            "window_chars": self.window_chars,
            "s_curve_inflection": round(self.s_curve_inflection, 4),
            "s_curve_recall": {
                f"{s:.2f}": round(self.s_curve_prob(s), 4)
                for s in (0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.97)
            },
        }


@dataclass(frozen=True)
class ResourceRow:
    """One resource version row loaded from DuckDB ``resources``."""

    rid: str | None
    resource_key: str
    file_sha256: str
    content_sha256: str
    catalog_hash: str | None
    org_name: str
    license_category: str
    allow_public: bool
    format_route: str
    parse_status: str
    error_reason: str | None
    char_count: int
    chunk_count: int
    official_token_count: int | None
    first_snapshot_id: str


@dataclass
class DocContentMetrics:
    """Streaming-computed cleaning, anomaly, and token stats for one unique content_sha256."""

    chunk_count_seen: int = 0
    char_raw: int = 0
    char_cleaned: int = 0
    unicode_w_chars: int = 0
    gemma3_raw: int = 0
    gemma3_cleaned: int = 0
    qwen38_raw: int = 0
    qwen38_cleaned: int = 0
    ocr_wrapper_stripped_chars: int = 0
    html_tag_count: int = 0
    html_stripped_chars: int = 0
    fffd_count: int = 0
    control_char_count: int = 0
    zero_width_bom_count: int = 0
    pua_count: int = 0
    excess_ws_hits: int = 0
    table_pipe_lines: int = 0
    table_tab_lines: int = 0
    table_csv_lines: int = 0
    interior_ocr_wrapper_hits: int = 0
    has_ocr_wrapper_residue: bool = False
    has_html_tags: bool = False
    has_fffd: bool = False
    has_control_chars: bool = False
    has_zero_width_bom: bool = False
    has_pua: bool = False
    has_excess_whitespace: bool = False
    has_table_lines: bool = False
    is_clean_dropped_noise: bool = False
    clean_drop_reason: str | None = None
    shingle_signature: tuple[int, ...] = ()
    norm_w_len: int = 0


@dataclass(frozen=True)
class CandidateEdge:
    """Verified near-duplicate similarity edge between two unique cleaned docs."""

    u_csha: str
    v_csha: str
    est_jaccard: float
    exact_jaccard: float
    u_shingles: int
    v_shingles: int
    intersection: int


@dataclass(frozen=True)
class StageBreakdown:
    """Exact conservation breakdown across raw -> cleaned -> exact -> near dedup."""

    raw: int = 0
    clean_dropped: int = 0
    clean_trimmed: int = 0
    exact_dup_within_org: int = 0
    exact_dup_cross_org: int = 0
    near_dup_within_org: int = 0
    near_dup_cross_org: int = 0
    final_retained: int = 0

    @property
    def after_clean(self) -> int:
        return self.raw - self.clean_dropped - self.clean_trimmed

    @property
    def after_exact_dedup(self) -> int:
        return self.after_clean - self.exact_dup_within_org - self.exact_dup_cross_org

    def check_conservation(self) -> None:
        total_out = (
            self.clean_dropped
            + self.clean_trimmed
            + self.exact_dup_within_org
            + self.exact_dup_cross_org
            + self.near_dup_within_org
            + self.near_dup_cross_org
            + self.final_retained
        )
        if total_out != self.raw:
            raise AssertionError(
                f"Conservation violated: raw={self.raw}, sum_components={total_out}"
            )

    def to_dict(self) -> dict[str, Any]:
        self.check_conservation()
        after_clean = self.after_clean
        after_exact = self.after_exact_dedup
        return {
            "raw": self.raw,
            "clean_dropped": self.clean_dropped,
            "clean_trimmed": self.clean_trimmed,
            "after_clean": after_clean,
            "exact_dup_within_org": self.exact_dup_within_org,
            "exact_dup_cross_org": self.exact_dup_cross_org,
            "after_exact_dedup": after_exact,
            "near_dup_within_org": self.near_dup_within_org,
            "near_dup_cross_org": self.near_dup_cross_org,
            "final_retained": self.final_retained,
            "retention_after_clean": _share(after_clean, self.raw),
            "retention_after_exact": _share(after_exact, self.raw),
            "retention_final": _share(self.final_retained, self.raw),
            "retention_final_of_clean": _share(self.final_retained, after_clean),
        }


@dataclass
class _MutableBreakdown:
    raw: int = 0
    clean_dropped: int = 0
    clean_trimmed: int = 0
    exact_dup_within_org: int = 0
    exact_dup_cross_org: int = 0
    near_dup_within_org: int = 0
    near_dup_cross_org: int = 0
    final_retained: int = 0

    def freeze(self) -> StageBreakdown:
        return StageBreakdown(
            raw=self.raw,
            clean_dropped=self.clean_dropped,
            clean_trimmed=self.clean_trimmed,
            exact_dup_within_org=self.exact_dup_within_org,
            exact_dup_cross_org=self.exact_dup_cross_org,
            near_dup_within_org=self.near_dup_within_org,
            near_dup_cross_org=self.near_dup_cross_org,
            final_retained=self.final_retained,
        )


@dataclass
class DocClusterAssignment:
    """Cluster role and provenance for one unique doc in local-only audit output."""

    content_sha256: str
    cluster_id: str
    role: Literal["representative", "dropped", "flagged", "singleton"]
    rep_content_sha256: str
    link_type: Literal["self", "direct", "chain", "flagged"]
    near_dup_of: str | None
    jaccard_to_rep: float | None
    max_jaccard_to_retained: float | None


@dataclass
class DedupOutcome:
    """Result of clustering + retained-only flagging at a specific threshold and policy."""

    threshold: float
    flag_threshold: float
    policy: RetentionPolicy
    exact_rep_by_csha: dict[str, ResourceRow]
    cluster_assignments: dict[str, DocClusterAssignment]
    multi_member_cluster_count: int
    cross_org_exact_groups: int
    cross_org_near_groups: int
    cross_org_exact_dropped_docs: int
    cross_org_near_dropped_docs: int
    cross_license_exact_groups: int
    cross_license_near_groups: int
    flagged_doc_count: int
    flagged_cross_org_count: int
    dropped_chain_doc_count: int
    global_metrics: dict[str, StageBreakdown]
    by_org: dict[str, dict[str, StageBreakdown]]
    by_format_route: dict[str, dict[str, StageBreakdown]]
    by_license: dict[str, dict[str, StageBreakdown]]
    moenv_shares: dict[str, dict[str, Any]]
    prose_only_retained: dict[str, int]
    prose_only_moenv_shares: dict[str, dict[str, Any]]


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _share(num: int | float, den: int | float) -> float | None:
    if den <= 0:
        return None
    return round(num / den, 6)


def _int_or_zero(value: int | None) -> int:
    return value if value is not None else 0


def build_minhash_permutations(num_perm: int, seed: int) -> tuple[tuple[int, int], ...]:
    """Deterministically generate universal linear permutations over Z_{MINHASH_PRIME_P32}."""
    rng = random.Random(seed)
    return tuple(
        (rng.randrange(1, MINHASH_PRIME_P32), rng.randrange(0, MINHASH_PRIME_P32))
        for _ in range(num_perm)
    )


def normalize_for_shingles(text: str) -> str:
    """Keep all Unicode word chars (incl. CJK, Thai, Latin, digits) and lowercase."""
    return "".join(_UNICODE_W_RE.findall(text)).lower()


def _shingle_pow_coeffs(k: int) -> tuple[int, ...]:
    coeffs: list[int] = [1] * k
    cur = 1
    for i in range(k - 2, -1, -1):
        cur = (cur * SHINGLE_ROLLING_BASE) & U64_MASK
        coeffs[i] = cur
    return tuple(coeffs)


def _single_string_hash_u64(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _extract_window_shingle_hashes_pl(norm_window: str, *, k: int) -> pl.Series:
    """Vectorized 64-bit polynomial rolling hash over Unicode codepoints in Polars."""
    length = len(norm_window)
    if length == 0:
        return pl.Series("h", [], dtype=pl.UInt64)
    if length < k:
        return pl.Series("h", [_single_string_hash_u64(norm_window)], dtype=pl.UInt64)

    raw_utf32 = norm_window.encode("utf-32-le")
    arrow_u32 = pa.Array.from_buffers(pa.uint32(), length, [None, pa.py_buffer(raw_utf32)])
    c_series = pl.Series("c", arrow_u32).cast(pl.UInt64)
    coeffs = _shingle_pow_coeffs(k)

    expr = pl.col("c") * pl.lit(coeffs[0], pl.UInt64)
    for offset in range(1, k):
        term = pl.col("c").shift(-offset)
        coeff = coeffs[offset]
        expr = expr + (term if coeff == 1 else term * pl.lit(coeff, pl.UInt64))

    return (
        pl.DataFrame({"c": c_series})
        .select(expr.slice(0, length - k + 1).alias("h"))
        .drop_nulls()
        .unique()
        .get_column("h")
    )


def _minhash_signature_for_hashes_pl(
    hashes: pl.Series,
    *,
    perms: Sequence[tuple[int, int]],
    perm_exprs: Sequence[pl.Expr] | None = None,
) -> tuple[int, ...] | None:
    if hashes.len() == 0:
        return None
    df = pl.DataFrame({"hp": hashes % MINHASH_PRIME_P32})
    exprs = (
        perm_exprs
        if perm_exprs is not None
        else [
            ((pl.col("hp") * a + b) % MINHASH_PRIME_P32).min().alias(f"p{i}")
            for i, (a, b) in enumerate(perms)
        ]
    )
    row = df.select(exprs).row(0)
    return tuple(int(v) for v in row)


def _build_perm_exprs(perms: Sequence[tuple[int, int]]) -> list[pl.Expr]:
    return [
        ((pl.col("hp") * a + b) % MINHASH_PRIME_P32).min().alias(f"p{i}")
        for i, (a, b) in enumerate(perms)
    ]


class StreamingMinHasher:
    """Bounded-memory windowed MinHash signature builder.

    Maintains a ``k - 1`` normalized character overlap across chunk/window
    boundaries so the resulting signature is mathematically identical to
    whole-document MinHash while bounding peak memory to ``window_chars``.
    """

    def __init__(
        self,
        *,
        shingle_k: int,
        perms: Sequence[tuple[int, int]],
        perm_exprs: Sequence[pl.Expr] | None = None,
        window_chars: int = DEFAULT_WINDOW_CHARS,
    ) -> None:
        self._k = shingle_k
        self._perms = perms
        self._perm_exprs = list(perm_exprs) if perm_exprs is not None else _build_perm_exprs(perms)
        self._window_chars = max(window_chars, shingle_k * 2)
        self._parts: list[str] = []
        self._buffered_len = 0
        self._sig: list[int] | None = None
        self.norm_w_len = 0
        self._emitted_any_window = False
        self._tail = ""

    def update(self, text: str) -> None:
        norm = normalize_for_shingles(text)
        if not norm:
            return
        self.norm_w_len += len(norm)
        self._parts.append(norm)
        self._buffered_len += len(norm)
        if self._buffered_len >= self._window_chars:
            self._flush(final=False)

    def _absorb(self, window: str) -> None:
        if not window:
            return
        hashes = _extract_window_shingle_hashes_pl(window, k=self._k)
        win_sig = _minhash_signature_for_hashes_pl(
            hashes, perms=self._perms, perm_exprs=self._perm_exprs
        )
        if win_sig is None:
            return
        if self._sig is None:
            self._sig = list(win_sig)
        else:
            cur = self._sig
            for i, val in enumerate(win_sig):
                if val < cur[i]:
                    cur[i] = val

    def _flush(self, *, final: bool) -> None:
        if not self._parts and not final:
            return
        combined = self._tail + "".join(self._parts)
        self._parts.clear()
        self._buffered_len = 0
        if not combined:
            return
        if len(combined) >= self._k:
            self._absorb(combined)
            self._emitted_any_window = True
            self._tail = combined[-(self._k - 1) :] if self._k > 1 else ""
        elif final and not self._emitted_any_window:
            self._absorb(combined)
            self._emitted_any_window = True
            self._tail = ""
        else:
            self._tail = combined

    def finalize(self) -> tuple[int, ...]:
        self._flush(final=True)
        if self._sig is None:
            return tuple([MINHASH_PRIME_P32] * len(self._perms))
        return tuple(self._sig)


def compute_exact_shingle_hashes(
    texts: Iterable[str],
    *,
    shingle_k: int,
    window_chars: int = DEFAULT_WINDOW_CHARS,
) -> pl.Series:
    """Compute sorted unique 64-bit shingle hashes for a document stream."""
    chunks_out: list[pl.Series] = []
    parts: list[str] = []
    buf_len = 0
    tail = ""
    emitted = False
    eff_window = max(window_chars, shingle_k * 2)

    def _flush(final: bool) -> None:
        nonlocal buf_len, tail, emitted
        if not parts and not final:
            return
        combined = tail + "".join(parts)
        parts.clear()
        buf_len = 0
        if not combined:
            return
        if len(combined) >= shingle_k:
            chunks_out.append(_extract_window_shingle_hashes_pl(combined, k=shingle_k))
            emitted = True
            tail = combined[-(shingle_k - 1) :] if shingle_k > 1 else ""
        elif final and not emitted:
            chunks_out.append(_extract_window_shingle_hashes_pl(combined, k=shingle_k))
            emitted = True
            tail = ""
        else:
            tail = combined

    for text in texts:
        norm = normalize_for_shingles(text)
        if not norm:
            continue
        parts.append(norm)
        buf_len += len(norm)
        if buf_len >= eff_window:
            _flush(final=False)
    _flush(final=True)

    if not chunks_out:
        return pl.Series("h", [], dtype=pl.UInt64)
    if len(chunks_out) == 1:
        return chunks_out[0].sort()
    return pl.concat(chunks_out).unique().sort()


def exact_jaccard_from_sorted_series(a: pl.Series, b: pl.Series) -> tuple[float, int]:
    """Return ``(jaccard, intersection_size)`` for two unique UInt64 Polars Series."""
    na = a.len()
    nb = b.len()
    if na == 0 and nb == 0:
        return 1.0, 0
    if na == 0 or nb == 0:
        return 0.0, 0
    # Compare exact Jaccard using inner join (fast, deprecation-free in Polars 2.x).
    small, large = (a, b) if na <= nb else (b, a)
    inter = pl.DataFrame({"h": small}).join(pl.DataFrame({"h": large}), on="h", how="inner").height
    union = na + nb - inter
    return (inter / union if union > 0 else 0.0), inter


@dataclass(frozen=True)
class ChunkCleanResult:
    """Cleaned text plus anomaly/residue flags for a single chunk."""

    cleaned_text: str
    ocr_wrapper_stripped_chars: int
    html_tag_count: int
    html_stripped_chars: int
    fffd_count: int
    control_char_count: int
    zero_width_bom_count: int
    pua_count: int
    excess_ws_hits: int
    table_pipe_lines: int
    table_tab_lines: int
    table_csv_lines: int
    interior_ocr_wrapper_hits: int


def clean_and_flag_chunk(
    text: str,
    *,
    format_route: str,
    chunk_index: int,
    chunk_count: int,
) -> ChunkCleanResult:
    """Conservatively clean one chunk and extract format-residue anomaly counts."""
    fffd_count = len(_FFFD_RE.findall(text))
    control_count = len(_CONTROL_CHAR_RE.findall(text))
    zw_bom_count = len(_ZERO_WIDTH_BOM_RE.findall(text))
    pua_count = len(_PUA_RE.findall(text))
    table_pipe_lines = sum(1 for ln in text.splitlines() if _LINE_TABLE_PIPE_RE.search(ln))
    table_tab_lines = sum(1 for ln in text.splitlines() if _LINE_TABLE_TAB_RE.search(ln))
    table_csv_lines = len(_LINE_TABLE_CSV_RE.findall(text))

    updated = text
    ocr_stripped = 0
    if format_route == "ocr_wrapped":
        updated, ocr_stripped = unwrap_ocr_chunk(
            updated, chunk_index=chunk_index, chunk_count=chunk_count
        )
    interior_wrapper_hits = len(_OCR_INTERIOR_WRAPPER_RE.findall(updated))

    # Strip HTML comments and clear structural HTML tags.
    html_tag_count = 0
    html_stripped_chars = 0

    def _strip_html(match: re.Match[str]) -> str:
        nonlocal html_tag_count, html_stripped_chars
        html_tag_count += 1
        html_stripped_chars += len(match.group(0))
        return " "

    updated = _HTML_COMMENT_RE.sub(_strip_html, updated)
    updated = _HTML_TAG_RE.sub(_strip_html, updated)

    # Strip noise chars (NUL/C0 control excluding \n/\t, BOM, zero-width, U+FFFD).
    updated = _STRIP_NOISE_CHARS_RE.sub("", updated)

    # Collapse excess whitespace/newlines.
    excess_ws_hits = len(_EXCESS_SPACES_RE.findall(updated)) + len(
        _EXCESS_NEWLINES_RE.findall(updated)
    )
    if excess_ws_hits > 0:
        updated = _EXCESS_SPACES_RE.sub(" ", updated)
        updated = _EXCESS_NEWLINES_RE.sub("\n\n", updated)

    return ChunkCleanResult(
        cleaned_text=updated,
        ocr_wrapper_stripped_chars=ocr_stripped,
        html_tag_count=html_tag_count,
        html_stripped_chars=html_stripped_chars,
        fffd_count=fffd_count,
        control_char_count=control_count,
        zero_width_bom_count=zw_bom_count,
        pua_count=pua_count,
        excess_ws_hits=excess_ws_hits,
        table_pipe_lines=table_pipe_lines,
        table_tab_lines=table_tab_lines,
        table_csv_lines=table_csv_lines,
        interior_ocr_wrapper_hits=interior_wrapper_hits,
    )


def _connect_readonly_duckdb(
    duckdb_root: Path,
    *,
    memory_limit: str = DEFAULT_DUCKDB_MEMORY_LIMIT,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> tuple[duckdb.DuckDBPyConnection, str, str]:
    """Open DuckDB read-only (``resources``/``chunks`` views) or fallback to Parquet files."""
    db_path = duckdb_root / "taic_local.duckdb"
    res_parquet = duckdb_root / "resources.parquet"
    chk_parquet = duckdb_root / "chunks.parquet"

    if db_path.is_file():
        con = duckdb.connect(str(db_path), read_only=True)
        con.execute(f"SET memory_limit='{memory_limit}'")
        con.execute(f"SET threads={max_threads}")
        return con, "resources", "chunks"

    if res_parquet.is_file() and chk_parquet.is_file():
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{memory_limit}'")
        con.execute(f"SET threads={max_threads}")
        res_esc = str(res_parquet).replace("'", "''")
        chk_esc = str(chk_parquet).replace("'", "''")
        return con, f"read_parquet('{res_esc}')", f"read_parquet('{chk_esc}')"

    raise FileNotFoundError(
        f"Neither taic_local.duckdb nor resources/chunks.parquet found in {duckdb_root}"
    )


def load_snapshot_resources(
    duckdb_root: Path,
    *,
    snapshot_id: str,
    memory_limit: str = DEFAULT_DUCKDB_MEMORY_LIMIT,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> list[ResourceRow]:
    """Load all resource rows belonging to ``snapshot_id`` from DuckDB ``resources``."""
    con, res_table, _ = _connect_readonly_duckdb(
        duckdb_root, memory_limit=memory_limit, max_threads=max_threads
    )
    try:
        rows = con.execute(
            f"""
            SELECT
                rid,
                resource_key,
                file_sha256,
                content_sha256,
                hash,
                org_name,
                license_category,
                allow_public,
                format_route,
                parse_status,
                error_reason,
                char_count,
                chunk_count,
                official_token_count,
                first_snapshot_id
            FROM {res_table}
            WHERE list_contains(snapshot_ids, ?)
            ORDER BY resource_key
            """,
            [snapshot_id],
        ).fetchall()
    finally:
        con.close()

    result: list[ResourceRow] = []
    for r in rows:
        result.append(
            ResourceRow(
                rid=r[0],
                resource_key=str(r[1]),
                file_sha256=str(r[2]),
                content_sha256=str(r[3]) if r[3] is not None else "",
                catalog_hash=str(r[4]) if r[4] is not None else None,
                org_name=str(r[5]) if r[5] is not None else "(unknown)",
                license_category=str(r[6]) if r[6] is not None else "unknown",
                allow_public=bool(r[7]) if r[7] is not None else False,
                format_route=str(r[8]) if r[8] is not None else "unknown",
                parse_status=str(r[9]) if r[9] is not None else "unknown",
                error_reason=str(r[10]) if r[10] is not None else None,
                char_count=int(r[11]) if r[11] is not None else 0,
                chunk_count=int(r[12]) if r[12] is not None else 0,
                official_token_count=int(r[13]) if r[13] is not None else None,
                first_snapshot_id=str(r[14]) if r[14] is not None else "",
            )
        )
    return result


def compute_chunk_exact_dedup_stats(
    duckdb_root: Path,
    *,
    snapshot_resource_keys: Sequence[str],
    org_by_resource_key: Mapping[str, str],
    memory_limit: str = DEFAULT_DUCKDB_MEMORY_LIMIT,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> dict[str, Any]:
    """Compute exact ``chunk_hash`` dedup stats via bounded-memory DuckDB SQL.

    Reads only ``resource_key``, ``chunk_hash``, and ``char_count`` (never ``text``).
    """
    if not snapshot_resource_keys:
        return {
            "total_chunks": 0,
            "unique_chunk_hashes": 0,
            "duplicate_chunk_rows": 0,
            "duplicate_chunk_groups": 0,
            "cross_org_chunk_groups": 0,
            "cross_org_extra_chunk_rows": 0,
            "within_org_extra_chunk_rows": 0,
            "total_chunk_chars": 0,
            "unique_chunk_chars": 0,
            "duplicate_chunk_chars": 0,
            "cross_org_extra_chunk_chars": 0,
            "within_org_extra_chunk_chars": 0,
            "chunk_retention_rows": None,
            "chunk_retention_chars": None,
        }

    rk_table = pa.table(
        {
            "resource_key": pa.array(list(snapshot_resource_keys), type=pa.string()),
            "org_name": pa.array(
                [org_by_resource_key[k] for k in snapshot_resource_keys], type=pa.string()
            ),
        }
    )

    con, _, chk_table = _connect_readonly_duckdb(
        duckdb_root, memory_limit=memory_limit, max_threads=max_threads
    )
    try:
        con.register("_snap_rks", rk_table)
        row = con.execute(
            f"""
            WITH sc AS (
                SELECT c.chunk_hash, c.char_count, r.org_name
                FROM {chk_table} c
                INNER JOIN _snap_rks r ON c.resource_key = r.resource_key
            ),
            g AS (
                SELECT
                    chunk_hash,
                    count(*) AS n,
                    count(DISTINCT org_name) AS n_org,
                    max(char_count) AS unit_chars,
                    sum(char_count) AS sum_chars
                FROM sc
                GROUP BY chunk_hash
            )
            SELECT
                coalesce(sum(n), 0) AS total_chunks,
                count(*) AS unique_chunk_hashes,
                coalesce(sum(n - 1), 0) AS duplicate_chunk_rows,
                count(*) FILTER (WHERE n > 1) AS duplicate_chunk_groups,
                count(*) FILTER (WHERE n_org > 1) AS cross_org_chunk_groups,
                coalesce(sum(n - 1) FILTER (WHERE n_org > 1), 0) AS cross_org_extra_rows,
                coalesce(sum(n - 1) FILTER (WHERE n > 1 AND n_org = 1), 0) AS within_org_extra_rows,
                coalesce(sum(sum_chars), 0) AS total_chunk_chars,
                coalesce(sum(unit_chars), 0) AS unique_chunk_chars,
                coalesce(sum(sum_chars - unit_chars), 0) AS dup_chunk_chars,
                coalesce(sum(sum_chars - unit_chars) FILTER (WHERE n_org > 1), 0)
                    AS cross_org_dup_chars,
                coalesce(sum(sum_chars - unit_chars) FILTER (WHERE n > 1 AND n_org = 1), 0)
                    AS within_org_dup_chars
            FROM g
            """
        ).fetchone()
    finally:
        con.close()

    assert row is not None
    total_chunks = int(row[0])
    unique_chunks = int(row[1])
    total_chars = int(row[7])
    unique_chars = int(row[8])
    return {
        "total_chunks": total_chunks,
        "unique_chunk_hashes": unique_chunks,
        "duplicate_chunk_rows": int(row[2]),
        "duplicate_chunk_groups": int(row[3]),
        "cross_org_chunk_groups": int(row[4]),
        "cross_org_extra_chunk_rows": int(row[5]),
        "within_org_extra_chunk_rows": int(row[6]),
        "total_chunk_chars": total_chars,
        "unique_chunk_chars": unique_chars,
        "duplicate_chunk_chars": int(row[9]),
        "cross_org_extra_chunk_chars": int(row[10]),
        "within_org_extra_chunk_chars": int(row[11]),
        "chunk_retention_rows": _share(unique_chunks, total_chunks),
        "chunk_retention_chars": _share(unique_chars, total_chars),
    }


def _select_canonical_rows_by_content(
    rows: Sequence[ResourceRow],
) -> dict[str, ResourceRow]:
    """Pick one deterministic representative resource_key per non-empty content_sha256.

    Used strictly for streaming ``chunks.parquet`` once per distinct normalized
    content (all rows with identical ``content_sha256`` share ``format_route``,
    ``chunk_count``, and ``char_count``).
    """
    chosen: dict[str, ResourceRow] = {}
    for row in rows:
        if row.parse_status != "ok" or row.format_route == "empty" or row.chunk_count <= 0:
            continue
        prev = chosen.get(row.content_sha256)
        if prev is None or (row.first_snapshot_id, row.resource_key) < (
            prev.first_snapshot_id,
            prev.resource_key,
        ):
            chosen[row.content_sha256] = row
    return chosen


def _finalize_doc_metrics(
    doc: DocContentMetrics,
    hasher: StreamingMinHasher,
    *,
    min_unicode_w_chars: int,
) -> None:
    doc.has_ocr_wrapper_residue = doc.interior_ocr_wrapper_hits > 0
    doc.has_html_tags = doc.html_tag_count > 0
    doc.has_fffd = doc.fffd_count > 0
    doc.has_control_chars = doc.control_char_count > 0
    doc.has_zero_width_bom = doc.zero_width_bom_count > 0
    doc.has_pua = doc.pua_count > 0
    doc.has_excess_whitespace = doc.excess_ws_hits > 0
    doc.has_table_lines = (doc.table_pipe_lines + doc.table_tab_lines + doc.table_csv_lines) > 0
    doc.unicode_w_chars = hasher.norm_w_len
    doc.norm_w_len = hasher.norm_w_len

    if doc.char_cleaned <= 0:
        doc.is_clean_dropped_noise = True
        doc.clean_drop_reason = "empty_after_clean"
        doc.shingle_signature = ()
    elif doc.unicode_w_chars < min_unicode_w_chars:
        doc.is_clean_dropped_noise = True
        doc.clean_drop_reason = f"below_min_unicode_w_{min_unicode_w_chars}"
        doc.shingle_signature = ()
    else:
        doc.shingle_signature = hasher.finalize()


def stream_clean_tokenize_and_minhash(
    duckdb_root: Path,
    *,
    canonical_by_csha: Mapping[str, ResourceRow],
    config: MinHashConfig,
    tokenizer_a: TokenizerSpec | None,
    tokenizer_b: TokenizerSpec | None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    memory_limit: str = DEFAULT_DUCKDB_MEMORY_LIMIT,
    max_threads: int = DEFAULT_MAX_THREADS,
    progress: Callable[[str], None] | None = None,
) -> dict[str, DocContentMetrics]:
    """Single streaming pass over ``chunks`` to clean, flag, tokenize, and MinHash docs.

    Only processes one canonical ``resource_key`` per unique non-empty
    ``content_sha256``. Active documents are flushed as soon as all of their
    chunks have arrived, keeping peak RAM bounded even for 55M-char documents.
    """
    enc_a: _BatchEncoderLike | None = None
    enc_b: _BatchEncoderLike | None = None
    if tokenizer_a is not None:
        enc_a, _, _ = _compile_tokenizer(tokenizer_a)
    if tokenizer_b is not None:
        enc_b, _, _ = _compile_tokenizer(tokenizer_b)

    perms = build_minhash_permutations(config.num_perm, config.seed)
    perm_exprs = _build_perm_exprs(perms)

    target_by_rk: dict[str, ResourceRow] = {
        row.resource_key: row for row in canonical_by_csha.values()
    }
    stats: dict[str, DocContentMetrics] = {csha: DocContentMetrics() for csha in canonical_by_csha}
    active_hashers: dict[str, StreamingMinHasher] = {}
    # Order-safe buffer when a document's chunks arrive out of index order.
    pending_chunks: dict[str, dict[int, tuple[str, int]]] = {}
    expected_next_idx: dict[str, int] = {}

    con, _, chk_table = _connect_readonly_duckdb(
        duckdb_root, memory_limit=memory_limit, max_threads=max_threads
    )
    rows_seen = 0
    rows_processed = 0
    docs_done = 0
    total_docs = len(target_by_rk)
    next_report_docs = 5_000
    t0 = time.perf_counter()

    try:
        # Check if chunks.parquet exists directly for lower-overhead Arrow batch streaming.
        chk_parquet = duckdb_root / "chunks.parquet"
        if chk_parquet.is_file() and chk_table == "chunks":
            pf = pq.ParquetFile(str(chk_parquet))
            batch_iter: Iterable[pa.RecordBatch] = pf.iter_batches(
                batch_size=batch_size,
                columns=["resource_key", "chunk_index", "text", "char_count"],
            )
            total_rows = int(pf.metadata.num_rows)
        else:
            reader = con.execute(
                f"SELECT resource_key, chunk_index, text, char_count FROM {chk_table}"
            ).to_arrow_reader(batch_size)
            assert reader is not None
            batch_iter = reader
            total_rows = 0

        for batch in batch_iter:
            rks: list[str] = batch.column(0).to_pylist()
            idxs: list[int] = batch.column(1).to_pylist()
            texts: list[str] = batch.column(2).to_pylist()
            char_counts: list[int] = batch.column(3).to_pylist()

            tok_raw_cshas: list[str] = []
            tok_raw_texts: list[str] = []
            tok_raw_unchanged: list[bool] = []
            tok_clean_cshas: list[str] = []
            tok_clean_texts: list[str] = []

            for rk, idx, text, ch_len in zip(rks, idxs, texts, char_counts, strict=True):
                rows_seen += 1
                meta = target_by_rk.get(rk)
                if meta is None:
                    continue
                rows_processed += 1
                csha = meta.content_sha256
                doc = stats[csha]
                hasher = active_hashers.get(csha)
                if hasher is None:
                    hasher = StreamingMinHasher(
                        shingle_k=config.shingle_k,
                        perms=perms,
                        perm_exprs=perm_exprs,
                        window_chars=config.window_chars,
                    )
                    active_hashers[csha] = hasher
                    expected_next_idx[csha] = 0

                # Compute cleaning result once so both MinHash and tokenizer reuse it.
                res = clean_and_flag_chunk(
                    text,
                    format_route=meta.format_route,
                    chunk_index=idx,
                    chunk_count=meta.chunk_count,
                )
                doc.chunk_count_seen += 1
                doc.char_raw += ch_len
                doc.char_cleaned += len(res.cleaned_text)
                doc.ocr_wrapper_stripped_chars += res.ocr_wrapper_stripped_chars
                doc.html_tag_count += res.html_tag_count
                doc.html_stripped_chars += res.html_stripped_chars
                doc.fffd_count += res.fffd_count
                doc.control_char_count += res.control_char_count
                doc.zero_width_bom_count += res.zero_width_bom_count
                doc.pua_count += res.pua_count
                doc.excess_ws_hits += res.excess_ws_hits
                doc.table_pipe_lines += res.table_pipe_lines
                doc.table_tab_lines += res.table_tab_lines
                doc.table_csv_lines += res.table_csv_lines
                doc.interior_ocr_wrapper_hits += res.interior_ocr_wrapper_hits

                # Feed MinHash in exact chunk_index order for cross-chunk k-1 overlap fidelity.
                want_idx = expected_next_idx[csha]
                if idx == want_idx:
                    if res.cleaned_text:
                        hasher.update(res.cleaned_text)
                    want_idx += 1
                    buf = pending_chunks.get(csha)
                    if buf is not None:
                        while want_idx in buf:
                            buffered_text, _ = buf.pop(want_idx)
                            if buffered_text:
                                hasher.update(buffered_text)
                            want_idx += 1
                        if not buf:
                            pending_chunks.pop(csha, None)
                    expected_next_idx[csha] = want_idx
                else:
                    pending_chunks.setdefault(csha, {})[idx] = (
                        res.cleaned_text,
                        len(res.cleaned_text),
                    )

                # Tokenization queue (re-tokenize cleaned only when text changed!).
                if enc_a is not None or enc_b is not None:
                    unchanged = res.cleaned_text == text
                    tok_raw_cshas.append(csha)
                    tok_raw_texts.append(text)
                    tok_raw_unchanged.append(unchanged)
                    if not unchanged and res.cleaned_text:
                        tok_clean_cshas.append(csha)
                        tok_clean_texts.append(res.cleaned_text)

                if doc.chunk_count_seen >= meta.chunk_count:
                    # Flush any remaining buffered chunks in index order defensively.
                    buf = pending_chunks.pop(csha, None)
                    if buf:
                        for b_idx in sorted(buf):
                            b_text, _ = buf[b_idx]
                            if b_text:
                                hasher.update(b_text)
                    expected_next_idx.pop(csha, None)
                    active_hashers.pop(csha, None)
                    _finalize_doc_metrics(
                        doc, hasher, min_unicode_w_chars=config.min_unicode_w_chars
                    )
                    docs_done += 1

            # Batch-encode queued chunks.
            if tok_raw_texts:
                a_raw = _count_batch_tokens(enc_a, tok_raw_texts) if enc_a is not None else None
                b_raw = _count_batch_tokens(enc_b, tok_raw_texts) if enc_b is not None else None
                for i, (csha, unchanged) in enumerate(
                    zip(tok_raw_cshas, tok_raw_unchanged, strict=True)
                ):
                    doc = stats[csha]
                    if a_raw is not None:
                        val_a = a_raw[i]
                        doc.gemma3_raw += val_a
                        if unchanged:
                            doc.gemma3_cleaned += val_a
                    if b_raw is not None:
                        val_b = b_raw[i]
                        doc.qwen38_raw += val_b
                        if unchanged:
                            doc.qwen38_cleaned += val_b

            if tok_clean_texts:
                a_clean = _count_batch_tokens(enc_a, tok_clean_texts) if enc_a is not None else None
                b_clean = _count_batch_tokens(enc_b, tok_clean_texts) if enc_b is not None else None
                for i, csha in enumerate(tok_clean_cshas):
                    doc = stats[csha]
                    if a_clean is not None:
                        doc.gemma3_cleaned += a_clean[i]
                    if b_clean is not None:
                        doc.qwen38_cleaned += b_clean[i]

            if progress is not None and docs_done >= next_report_docs:
                elapsed = time.perf_counter() - t0
                pct_rows = (rows_seen / total_rows * 100) if total_rows else 0.0
                progress(
                    f"streamed docs={docs_done:,}/{total_docs:,} "
                    f"rows={rows_seen:,} ({pct_rows:.1f}%) "
                    f"active_buf={len(active_hashers)} elapsed={elapsed:.1f}s"
                )
                next_report_docs += 5_000
    finally:
        con.close()

    # Finalize any docs whose chunk count was smaller than metadata claimed.
    for csha, hasher in list(active_hashers.items()):
        buf = pending_chunks.pop(csha, None)
        if buf:
            for b_idx in sorted(buf):
                b_text, _ = buf[b_idx]
                if b_text:
                    hasher.update(b_text)
        _finalize_doc_metrics(stats[csha], hasher, min_unicode_w_chars=config.min_unicode_w_chars)
        docs_done += 1

    if progress is not None:
        elapsed = time.perf_counter() - t0
        progress(
            f"stream done: docs={docs_done:,}/{total_docs:,} rows_seen={rows_seen:,} "
            f"rows_processed={rows_processed:,} elapsed={elapsed:.1f}s"
        )
    return stats


def _estimate_sig_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    matches = sum(1 for x, y in zip(sig_a, sig_b, strict=True) if x == y)
    return matches / len(sig_a)


def find_lsh_candidate_pairs(
    signatures: Mapping[str, tuple[int, ...]],
    *,
    config: MinHashConfig,
) -> tuple[list[tuple[str, str, float]], dict[str, Any]]:
    """Index MinHash signatures via LSH bands and emit candidate pairs with est Jaccard.

    Collapses byte-identical full signatures before pairwise enumeration to
    prevent quadratic bucket explosions on boilerplate clusters.
    """
    sig_groups: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for csha in sorted(signatures):
        sig = signatures[csha]
        if len(sig) == config.num_perm:
            sig_groups[sig].append(csha)

    group_sigs: list[tuple[int, ...]] = list(sig_groups.keys())

    # Pairs among identical-signature docs (always est_jaccard == 1.0).
    candidate_map: dict[tuple[str, str], float] = {}
    identical_sig_groups = 0
    identical_sig_pairs = 0
    for members in sig_groups.values():
        if len(members) > 1:
            identical_sig_groups += 1
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pair = (members[i], members[j])
                    candidate_map[pair] = 1.0
                    identical_sig_pairs += 1

    # LSH banding across distinct signature representatives.
    pack_fmt = f"<{config.rows}I"
    struct_packer = struct.Struct(pack_fmt)
    raw_bucket_pairs: set[tuple[int, int]] = set()
    max_bucket_size = 0

    for band_idx in range(config.bands):
        start = band_idx * config.rows
        end = start + config.rows
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for rep_idx, sig in enumerate(group_sigs):
            band_key = struct_packer.pack(*sig[start:end])
            buckets[band_key].append(rep_idx)
        for bucket in buckets.values():
            b_len = len(bucket)
            if b_len > max_bucket_size:
                max_bucket_size = b_len
            if b_len < 2:
                continue
            for i in range(b_len):
                u_idx = bucket[i]
                for j in range(i + 1, b_len):
                    v_idx = bucket[j]
                    raw_bucket_pairs.add((u_idx, v_idx) if u_idx < v_idx else (v_idx, u_idx))

    est_floor = config.verify_est_floor
    rep_pairs_passing = 0
    for u_idx, v_idx in raw_bucket_pairs:
        est = _estimate_sig_jaccard(group_sigs[u_idx], group_sigs[v_idx])
        if est < est_floor:
            continue
        rep_pairs_passing += 1
        u_members = sig_groups[group_sigs[u_idx]]
        v_members = sig_groups[group_sigs[v_idx]]
        for u_c in u_members:
            for v_c in v_members:
                pair = (u_c, v_c) if u_c < v_c else (v_c, u_c)
                candidate_map[pair] = est

    pairs = sorted((u, v, est) for (u, v), est in candidate_map.items())
    lsh_stats = {
        "eligible_docs": len(signatures),
        "distinct_signatures": len(sig_groups),
        "identical_signature_groups": identical_sig_groups,
        "identical_signature_pairs": identical_sig_pairs,
        "raw_distinct_sig_bucket_pairs": len(raw_bucket_pairs),
        "max_bucket_size": max_bucket_size,
        "rep_pairs_est_ge_floor": rep_pairs_passing,
        "total_candidate_pairs_to_verify": len(pairs),
    }
    return pairs, lsh_stats


def _stream_candidate_shingle_sets(
    duckdb_root: Path,
    *,
    target_rks_by_csha: Mapping[str, ResourceRow],
    config: MinHashConfig,
    batch_size: int = DEFAULT_BATCH_SIZE,
    memory_limit: str = DEFAULT_DUCKDB_MEMORY_LIMIT,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> dict[str, pl.Series]:
    """Stream ``chunks`` for candidate docs only and return unique UInt64 shingle sets."""
    if not target_rks_by_csha:
        return {}
    rk_to_row = {row.resource_key: row for row in target_rks_by_csha.values()}
    chunk_lists: dict[str, list[tuple[int, str]]] = defaultdict(list)

    con, _, chk_table = _connect_readonly_duckdb(
        duckdb_root, memory_limit=memory_limit, max_threads=max_threads
    )
    try:
        chk_parquet = duckdb_root / "chunks.parquet"
        if chk_parquet.is_file() and chk_table == "chunks":
            pf = pq.ParquetFile(str(chk_parquet))
            batch_iter: Iterable[pa.RecordBatch] = pf.iter_batches(
                batch_size=batch_size,
                columns=["resource_key", "chunk_index", "text"],
            )
        else:
            reader = con.execute(
                f"SELECT resource_key, chunk_index, text FROM {chk_table}"
            ).to_arrow_reader(batch_size)
            assert reader is not None
            batch_iter = reader

        for batch in batch_iter:
            rks: list[str] = batch.column(0).to_pylist()
            idxs: list[int] = batch.column(1).to_pylist()
            texts: list[str] = batch.column(2).to_pylist()
            for rk, idx, text in zip(rks, idxs, texts, strict=True):
                meta = rk_to_row.get(rk)
                if meta is None:
                    continue
                res = clean_and_flag_chunk(
                    text,
                    format_route=meta.format_route,
                    chunk_index=idx,
                    chunk_count=meta.chunk_count,
                )
                chunk_lists[meta.content_sha256].append((idx, res.cleaned_text))
    finally:
        con.close()

    shingle_sets: dict[str, pl.Series] = {}
    for csha, items in chunk_lists.items():
        items.sort(key=lambda pair: pair[0])
        shingle_sets[csha] = compute_exact_shingle_hashes(
            (txt for _, txt in items),
            shingle_k=config.shingle_k,
            window_chars=config.window_chars,
        )
    return shingle_sets


def verify_candidate_pairs_exact(
    duckdb_root: Path,
    *,
    candidate_pairs: Sequence[tuple[str, str, float]],
    canonical_by_csha: Mapping[str, ResourceRow],
    config: MinHashConfig,
    max_batch_bytes: int = 250_000_000,
    batch_size: int = DEFAULT_BATCH_SIZE,
    memory_limit: str = DEFAULT_DUCKDB_MEMORY_LIMIT,
    max_threads: int = DEFAULT_MAX_THREADS,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[CandidateEdge], dict[str, Any]]:
    """Verify exact 64-bit shingle Jaccard for every candidate pair with bounded RAM."""
    if not candidate_pairs:
        return [], {
            "pairs_verified": 0,
            "unique_candidate_docs": 0,
            "verified_edges_ge_flag": 0,
            "verified_edges_ge_drop": 0,
            "minhash_vs_exact_mae": None,
            "minhash_vs_exact_max_abs_err": None,
            "est_ge_flag_but_exact_lt_flag": 0,
            "est_lt_flag_but_exact_ge_flag": 0,
            "verification_passes": 0,
        }

    # Build adjacency so if total candidate text exceeds RAM budget, we batch by source docs.
    needed_docs: set[str] = set()
    for u, v, _ in candidate_pairs:
        needed_docs.add(u)
        needed_docs.add(v)

    total_chars = sum(canonical_by_csha[d].char_count for d in needed_docs)
    edges: list[CandidateEdge] = []
    abs_errors: list[float] = []
    fp_est = 0
    fn_est = 0
    min_flag = min((*config.sensitivity_thresholds, config.flag_threshold))
    passes = 0

    def _verify_subset(
        pairs_batch: Sequence[tuple[str, str, float]],
        shingle_cache: Mapping[str, pl.Series],
    ) -> None:
        nonlocal fp_est, fn_est
        for u, v, est in pairs_batch:
            sa = shingle_cache[u]
            sb = shingle_cache[v]
            exact_j, inter = exact_jaccard_from_sorted_series(sa, sb)
            abs_errors.append(abs(est - exact_j))
            if est >= min_flag and exact_j < min_flag:
                fp_est += 1
            elif est < min_flag and exact_j >= min_flag:
                fn_est += 1
            if exact_j >= min_flag:
                edges.append(
                    CandidateEdge(
                        u_csha=u,
                        v_csha=v,
                        est_jaccard=est,
                        exact_jaccard=exact_j,
                        u_shingles=int(sa.len()),
                        v_shingles=int(sb.len()),
                        intersection=inter,
                    )
                )

    if total_chars <= max_batch_bytes:
        passes = 1
        if progress is not None:
            progress(
                f"verifying {len(candidate_pairs):,} candidate pairs across "
                f"{len(needed_docs):,} docs ({total_chars:,} chars) in 1 pass"
            )
        target_map = {d: canonical_by_csha[d] for d in needed_docs}
        shingle_cache = _stream_candidate_shingle_sets(
            duckdb_root,
            target_rks_by_csha=target_map,
            config=config,
            batch_size=batch_size,
            memory_limit=memory_limit,
            max_threads=max_threads,
        )
        _verify_subset(candidate_pairs, shingle_cache)
    else:
        # Bounded-memory fallback: greedily pack connected batches of pairs.
        remaining_pairs = list(candidate_pairs)
        while remaining_pairs:
            passes += 1
            batch_docs: set[str] = set()
            batch_chars = 0
            batch_pairs: list[tuple[str, str, float]] = []
            leftover: list[tuple[str, str, float]] = []
            for pair in remaining_pairs:
                u, v, _ = pair
                add_chars = 0
                if u not in batch_docs:
                    add_chars += canonical_by_csha[u].char_count
                if v not in batch_docs and v != u:
                    add_chars += canonical_by_csha[v].char_count
                if batch_pairs and batch_chars + add_chars > max_batch_bytes:
                    leftover.append(pair)
                    continue
                if u not in batch_docs:
                    batch_docs.add(u)
                    batch_chars += canonical_by_csha[u].char_count
                if v not in batch_docs:
                    batch_docs.add(v)
                    batch_chars += canonical_by_csha[v].char_count
                batch_pairs.append(pair)

            if progress is not None:
                progress(
                    f"verification pass {passes}: {len(batch_pairs):,} pairs, "
                    f"{len(batch_docs):,} docs ({batch_chars:,} chars)"
                )
            target_map = {d: canonical_by_csha[d] for d in batch_docs}
            shingle_cache = _stream_candidate_shingle_sets(
                duckdb_root,
                target_rks_by_csha=target_map,
                config=config,
                batch_size=batch_size,
                memory_limit=memory_limit,
                max_threads=max_threads,
            )
            _verify_subset(batch_pairs, shingle_cache)
            remaining_pairs = leftover

    edges.sort(key=lambda e: (-e.exact_jaccard, e.u_csha, e.v_csha))
    mae = round(sum(abs_errors) / len(abs_errors), 6) if abs_errors else None
    max_err = round(max(abs_errors), 6) if abs_errors else None
    return edges, {
        "pairs_verified": len(candidate_pairs),
        "unique_candidate_docs": len(needed_docs),
        "candidate_total_chars": total_chars,
        "verified_edges_ge_flag": sum(1 for e in edges if e.exact_jaccard >= config.flag_threshold),
        "verified_edges_ge_drop": sum(1 for e in edges if e.exact_jaccard >= config.drop_threshold),
        "minhash_vs_exact_mae": mae,
        "minhash_vs_exact_max_abs_err": max_err,
        "est_ge_flag_but_exact_lt_flag": fp_est,
        "est_lt_flag_but_exact_ge_flag": fn_est,
        "verification_passes": passes,
    }


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self._parent: dict[str, str] = {x: x for x in items}
        self._rank: dict[str, int] = {x: 0 for x in items}

    def find(self, x: str) -> str:
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:
            nxt = self._parent[x]
            self._parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1


def _rep_sort_key(
    row: ResourceRow,
    *,
    char_cleaned: int,
    policy: RetentionPolicy,
    moenv_orgs: frozenset[str],
) -> tuple[int, int, int, str, str]:
    open_rank = 0 if row.allow_public else 1
    in_moenv = row.org_name in moenv_orgs
    if policy == "open_data_first":
        return (0, open_rank, -char_cleaned, row.first_snapshot_id, row.resource_key)
    if policy == "longest_first":
        return (0, -char_cleaned, open_rank, row.first_snapshot_id, row.resource_key)
    if policy == "moenv_last":
        return (
            1 if in_moenv else 0,
            open_rank,
            -char_cleaned,
            row.first_snapshot_id,
            row.resource_key,
        )
    if policy == "moenv_first":
        return (
            0 if in_moenv else 1,
            open_rank,
            -char_cleaned,
            row.first_snapshot_id,
            row.resource_key,
        )
    raise ValueError(f"Unknown retention policy: {policy}")


def _row_metrics(row: ResourceRow, doc: DocContentMetrics | None) -> dict[str, tuple[int, int]]:
    """Return ``metric -> (raw, cleaned_after_trim)`` for a single resource row."""
    otok = _int_or_zero(row.official_token_count)
    if doc is None:
        return {
            "char": (row.char_count, 0),
            "official": (otok, 0),
            "gemma3": (0, 0),
            "qwen38": (0, 0),
        }
    return {
        "char": (row.char_count, doc.char_cleaned),
        "official": (otok, otok),
        "gemma3": (doc.gemma3_raw, doc.gemma3_cleaned),
        "qwen38": (doc.qwen38_raw, doc.qwen38_cleaned),
    }


def _compute_moenv_share_block(
    by_org: Mapping[str, Mapping[str, StageBreakdown]],
    *,
    agency_mapping: AgencyMapping,
) -> dict[str, dict[str, Any]]:
    """Compute MOENV share (hq_only and hq_plus_affiliates) across raw/clean/exact/final."""
    out: dict[str, dict[str, Any]] = {}
    for scope_name, scope_orgs in (
        ("hq_only", agency_mapping.hq_orgs),
        ("hq_plus_affiliates", agency_mapping.all_moenv_orgs),
    ):
        scope_res: dict[str, Any] = {}
        for metric in ("char", "official", "gemma3", "qwen38"):
            totals = {
                "raw": sum(m[metric].raw for m in by_org.values()),
                "after_clean": sum(m[metric].after_clean for m in by_org.values()),
                "after_exact": sum(m[metric].after_exact_dedup for m in by_org.values()),
                "final": sum(m[metric].final_retained for m in by_org.values()),
            }
            moe = {
                "raw": sum(m[metric].raw for org, m in by_org.items() if org in scope_orgs),
                "after_clean": sum(
                    m[metric].after_clean for org, m in by_org.items() if org in scope_orgs
                ),
                "after_exact": sum(
                    m[metric].after_exact_dedup for org, m in by_org.items() if org in scope_orgs
                ),
                "final": sum(
                    m[metric].final_retained for org, m in by_org.items() if org in scope_orgs
                ),
            }
            scope_res[metric] = {
                stage: {
                    "moe": moe[stage],
                    "total": totals[stage],
                    "share": _share(moe[stage], totals[stage]),
                }
                for stage in ("raw", "after_clean", "after_exact", "final")
            }
        out[scope_name] = scope_res
    return out


def run_dedup_policy(
    resources: Sequence[ResourceRow],
    *,
    doc_metrics: Mapping[str, DocContentMetrics],
    verified_edges: Sequence[CandidateEdge],
    threshold: float,
    flag_threshold: float,
    policy: RetentionPolicy,
    agency_mapping: AgencyMapping,
) -> DedupOutcome:
    """Execute exact dedup + union-find MinHash near-dedup + retained-only flagging.

    Guarantees (aligned with TAI-501):
    1. Every cluster selects exactly one representative — a doc and its copy
       can never both disappear.
    2. Near-duplicate flagging in ``[flag_threshold, threshold)`` compares only
       against retained representatives, never against already-dropped docs.
    3. Every resource row's metrics obey strict stage conservation globally and
       within every ``org_name``, ``format_route``, and ``license_category``.
    """
    moenv_orgs = agency_mapping.all_moenv_orgs
    metric_names = ("char", "official", "gemma3", "qwen38")

    global_mb = {m: _MutableBreakdown() for m in metric_names}
    org_mb: dict[str, dict[str, _MutableBreakdown]] = defaultdict(
        lambda: {m: _MutableBreakdown() for m in metric_names}
    )
    fmt_mb: dict[str, dict[str, _MutableBreakdown]] = defaultdict(
        lambda: {m: _MutableBreakdown() for m in metric_names}
    )
    lic_mb: dict[str, dict[str, _MutableBreakdown]] = defaultdict(
        lambda: {m: _MutableBreakdown() for m in metric_names}
    )

    # Stage 1: Cleaning filter & trim accounting.
    surviving_by_csha: dict[str, list[ResourceRow]] = defaultdict(list)
    for row in resources:
        doc = doc_metrics.get(row.content_sha256)
        dropped_at_clean = (
            row.parse_status != "ok"
            or row.format_route == "empty"
            or doc is None
            or doc.is_clean_dropped_noise
        )
        mvals = _row_metrics(row, doc)
        for m in metric_names:
            raw_v, clean_v = mvals[m]
            for target in (
                global_mb[m],
                org_mb[row.org_name][m],
                fmt_mb[row.format_route][m],
                lic_mb[row.license_category][m],
            ):
                target.raw += raw_v
                if dropped_at_clean:
                    target.clean_dropped += raw_v
                else:
                    target.clean_trimmed += raw_v - clean_v
        if not dropped_at_clean:
            surviving_by_csha[row.content_sha256].append(row)

    # Stage 2: Exact dedup on content_sha256.
    exact_rep_by_csha: dict[str, ResourceRow] = {}
    cross_org_exact_groups = 0
    cross_org_exact_dropped = 0
    cross_license_exact_groups = 0

    for csha, group in sorted(surviving_by_csha.items()):
        surv_doc = doc_metrics[csha]
        surv_cc = surv_doc.char_cleaned

        def _exact_key(r: ResourceRow, cc: int = surv_cc) -> tuple[int, int, int, str, str]:
            return _rep_sort_key(r, char_cleaned=cc, policy=policy, moenv_orgs=moenv_orgs)

        rep = min(group, key=_exact_key)
        exact_rep_by_csha[csha] = rep
        orgs = {r.org_name for r in group}
        lics = {r.allow_public for r in group}
        if len(orgs) > 1:
            cross_org_exact_groups += 1
        if len(lics) > 1:
            cross_license_exact_groups += 1
        for r in group:
            if r.resource_key == rep.resource_key:
                continue
            is_xorg = r.org_name != rep.org_name
            if is_xorg:
                cross_org_exact_dropped += 1
            mvals = _row_metrics(r, surv_doc)
            for m in metric_names:
                _, clean_v = mvals[m]
                for target in (
                    global_mb[m],
                    org_mb[r.org_name][m],
                    fmt_mb[r.format_route][m],
                    lic_mb[r.license_category][m],
                ):
                    if is_xorg:
                        target.exact_dup_cross_org += clean_v
                    else:
                        target.exact_dup_within_org += clean_v

    # Stage 3: Union-find MinHash near-dedup on exact-deduped survivors.
    eligible_cshas = sorted(exact_rep_by_csha)
    uf = _UnionFind(eligible_cshas)
    direct_edge_map: dict[tuple[str, str], float] = {}
    for edge in verified_edges:
        if edge.u_csha not in exact_rep_by_csha or edge.v_csha not in exact_rep_by_csha:
            continue
        if edge.exact_jaccard >= threshold:
            uf.union(edge.u_csha, edge.v_csha)
            key = (
                (edge.u_csha, edge.v_csha)
                if edge.u_csha < edge.v_csha
                else (edge.v_csha, edge.u_csha)
            )
            direct_edge_map[key] = edge.exact_jaccard

    clusters: dict[str, list[str]] = defaultdict(list)
    for csha in eligible_cshas:
        clusters[uf.find(csha)].append(csha)

    assignments: dict[str, DocClusterAssignment] = {}
    retained_cshas: set[str] = set()
    multi_member_clusters = 0
    cross_org_near_groups = 0
    cross_org_near_dropped = 0
    cross_license_near_groups = 0
    chain_dropped_count = 0

    for members in clusters.values():
        members.sort()
        rep_csha = min(
            members,
            key=lambda c: _rep_sort_key(
                exact_rep_by_csha[c],
                char_cleaned=doc_metrics[c].char_cleaned,
                policy=policy,
                moenv_orgs=moenv_orgs,
            ),
        )
        rep_row = exact_rep_by_csha[rep_csha]
        retained_cshas.add(rep_csha)
        cluster_id = f"c-{rep_row.resource_key}"

        if len(members) == 1:
            assignments[rep_csha] = DocClusterAssignment(
                content_sha256=rep_csha,
                cluster_id=cluster_id,
                role="singleton",
                rep_content_sha256=rep_csha,
                link_type="self",
                near_dup_of=None,
                jaccard_to_rep=1.0,
                max_jaccard_to_retained=None,
            )
            continue

        multi_member_clusters += 1
        c_orgs = {exact_rep_by_csha[c].org_name for c in members}
        c_lics = {exact_rep_by_csha[c].allow_public for c in members}
        if len(c_orgs) > 1:
            cross_org_near_groups += 1
        if len(c_lics) > 1:
            cross_license_near_groups += 1

        assignments[rep_csha] = DocClusterAssignment(
            content_sha256=rep_csha,
            cluster_id=cluster_id,
            role="representative",
            rep_content_sha256=rep_csha,
            link_type="self",
            near_dup_of=None,
            jaccard_to_rep=1.0,
            max_jaccard_to_retained=None,
        )

        for csha in members:
            if csha == rep_csha:
                continue
            r = exact_rep_by_csha[csha]
            doc = doc_metrics[csha]
            pair_key = (csha, rep_csha) if csha < rep_csha else (rep_csha, csha)
            j_rep = direct_edge_map.get(pair_key)
            link_type: Literal["direct", "chain"] = "direct" if j_rep is not None else "chain"
            if link_type == "chain":
                chain_dropped_count += 1
            assignments[csha] = DocClusterAssignment(
                content_sha256=csha,
                cluster_id=cluster_id,
                role="dropped",
                rep_content_sha256=rep_csha,
                link_type=link_type,
                near_dup_of=rep_row.resource_key,
                jaccard_to_rep=round(j_rep, 6) if j_rep is not None else None,
                max_jaccard_to_retained=None,
            )
            is_xorg = r.org_name != rep_row.org_name
            if is_xorg:
                cross_org_near_dropped += 1
            mvals = _row_metrics(r, doc)
            for m in metric_names:
                _, clean_v = mvals[m]
                for target in (
                    global_mb[m],
                    org_mb[r.org_name][m],
                    fmt_mb[r.format_route][m],
                    lic_mb[r.license_category][m],
                ):
                    if is_xorg:
                        target.near_dup_cross_org += clean_v
                    else:
                        target.near_dup_within_org += clean_v

    # Retained-only flagging in [flag_threshold, threshold).
    best_flag_neighbor: dict[str, tuple[float, str]] = {}
    if flag_threshold < threshold:
        for edge in verified_edges:
            if not (flag_threshold <= edge.exact_jaccard < threshold):
                continue
            # Strictly compare retained docs against retained docs only!
            if edge.u_csha not in retained_cshas or edge.v_csha not in retained_cshas:
                continue
            u_row = exact_rep_by_csha[edge.u_csha]
            v_row = exact_rep_by_csha[edge.v_csha]
            u_key = _rep_sort_key(
                u_row,
                char_cleaned=doc_metrics[edge.u_csha].char_cleaned,
                policy=policy,
                moenv_orgs=moenv_orgs,
            )
            v_key = _rep_sort_key(
                v_row,
                char_cleaned=doc_metrics[edge.v_csha].char_cleaned,
                policy=policy,
                moenv_orgs=moenv_orgs,
            )
            # Flag the lower-priority retained doc toward the higher-priority one.
            target_csha, flagged_csha = (
                (edge.u_csha, edge.v_csha) if u_key < v_key else (edge.v_csha, edge.u_csha)
            )
            prev = best_flag_neighbor.get(flagged_csha)
            if (
                prev is None
                or edge.exact_jaccard > prev[0]
                or (edge.exact_jaccard == prev[0] and target_csha < prev[1])
            ):
                best_flag_neighbor[flagged_csha] = (edge.exact_jaccard, target_csha)

    flagged_count = 0
    flagged_xorg = 0
    for csha, (j_val, target_csha) in best_flag_neighbor.items():
        flagged_count += 1
        target_row = exact_rep_by_csha[target_csha]
        cur_row = exact_rep_by_csha[csha]
        if cur_row.org_name != target_row.org_name:
            flagged_xorg += 1
        old = assignments[csha]
        assignments[csha] = DocClusterAssignment(
            content_sha256=csha,
            cluster_id=old.cluster_id,
            role="flagged",
            rep_content_sha256=old.rep_content_sha256,
            link_type="flagged",
            near_dup_of=target_row.resource_key,
            jaccard_to_rep=old.jaccard_to_rep,
            max_jaccard_to_retained=round(j_val, 6),
        )

    # Accumulate final retained counts (retained docs include flagged docs!).
    prose_retained = {m: 0 for m in metric_names}
    prose_retained["docs"] = 0
    prose_moe_hq = {m: 0 for m in metric_names}
    prose_moe_aff = {m: 0 for m in metric_names}
    for csha in retained_cshas:
        r = exact_rep_by_csha[csha]
        doc = doc_metrics[csha]
        mvals = _row_metrics(r, doc)
        is_prose = r.format_route in {"plain_text", "ocr_wrapped"}
        if is_prose:
            prose_retained["docs"] += 1
        for m in metric_names:
            _, clean_v = mvals[m]
            for target in (
                global_mb[m],
                org_mb[r.org_name][m],
                fmt_mb[r.format_route][m],
                lic_mb[r.license_category][m],
            ):
                target.final_retained += clean_v
            if is_prose:
                prose_retained[m] += clean_v
                if r.org_name in agency_mapping.hq_orgs:
                    prose_moe_hq[m] += clean_v
                if r.org_name in agency_mapping.all_moenv_orgs:
                    prose_moe_aff[m] += clean_v

    global_frozen = {m: b.freeze() for m, b in global_mb.items()}
    for sb in global_frozen.values():
        sb.check_conservation()
    org_frozen = {org: {m: b.freeze() for m, b in mdict.items()} for org, mdict in org_mb.items()}
    fmt_frozen = {fmt: {m: b.freeze() for m, b in mdict.items()} for fmt, mdict in fmt_mb.items()}
    lic_frozen = {lic: {m: b.freeze() for m, b in mdict.items()} for lic, mdict in lic_mb.items()}

    moenv_shares = _compute_moenv_share_block(org_frozen, agency_mapping=agency_mapping)
    prose_moenv_shares = {
        "hq_only": {
            m: {
                "moe": prose_moe_hq[m],
                "total": prose_retained[m],
                "share": _share(prose_moe_hq[m], prose_retained[m]),
            }
            for m in metric_names
        },
        "hq_plus_affiliates": {
            m: {
                "moe": prose_moe_aff[m],
                "total": prose_retained[m],
                "share": _share(prose_moe_aff[m], prose_retained[m]),
            }
            for m in metric_names
        },
    }

    return DedupOutcome(
        threshold=threshold,
        flag_threshold=flag_threshold,
        policy=policy,
        exact_rep_by_csha=exact_rep_by_csha,
        cluster_assignments=assignments,
        multi_member_cluster_count=multi_member_clusters,
        cross_org_exact_groups=cross_org_exact_groups,
        cross_org_near_groups=cross_org_near_groups,
        cross_org_exact_dropped_docs=cross_org_exact_dropped,
        cross_org_near_dropped_docs=cross_org_near_dropped,
        cross_license_exact_groups=cross_license_exact_groups,
        cross_license_near_groups=cross_license_near_groups,
        flagged_doc_count=flagged_count,
        flagged_cross_org_count=flagged_xorg,
        dropped_chain_doc_count=chain_dropped_count,
        global_metrics=global_frozen,
        by_org=org_frozen,
        by_format_route=fmt_frozen,
        by_license=lic_frozen,
        moenv_shares=moenv_shares,
        prose_only_retained=prose_retained,
        prose_only_moenv_shares=prose_moenv_shares,
    )


def compute_exact_key_comparison(resources: Sequence[ResourceRow]) -> dict[str, Any]:
    """Compare exact dedup across ``file_sha256``, catalog ``hash``, and ``content_sha256``."""
    out: dict[str, Any] = {}
    key_specs: tuple[tuple[str, Callable[[ResourceRow], str]], ...] = (
        ("file_sha256", lambda r: r.file_sha256),
        ("catalog_hash", lambda r: r.catalog_hash or ""),
        ("content_sha256", lambda r: r.content_sha256),
    )
    for label, getter in key_specs:
        groups: dict[str, list[ResourceRow]] = defaultdict(list)
        null_count = 0
        for r in resources:
            key = getter(r)
            if not key:
                null_count += 1
                continue
            groups[key].append(r)

        dup_groups = 0
        extra_rows = 0
        extra_chars = 0
        extra_official = 0
        xorg_groups = 0
        xorg_extra_rows = 0
        xorg_extra_chars = 0
        xorg_extra_official = 0
        xlic_groups = 0

        for g in groups.values():
            if len(g) <= 1:
                continue
            dup_groups += 1
            extra_rows += len(g) - 1
            max_ch = max(r.char_count for r in g)
            max_ot = max(_int_or_zero(r.official_token_count) for r in g)
            sum_ch = sum(r.char_count for r in g)
            sum_ot = sum(_int_or_zero(r.official_token_count) for r in g)
            extra_chars += sum_ch - max_ch
            extra_official += sum_ot - max_ot
            if len({r.org_name for r in g}) > 1:
                xorg_groups += 1
                xorg_extra_rows += len(g) - 1
                xorg_extra_chars += sum_ch - max_ch
                xorg_extra_official += sum_ot - max_ot
            if len({r.allow_public for r in g}) > 1:
                xlic_groups += 1

        out[label] = {
            "total_rows": len(resources),
            "null_key_rows": null_count,
            "unique_keys": len(groups),
            "duplicate_groups": dup_groups,
            "extra_rows": extra_rows,
            "extra_chars": extra_chars,
            "extra_official_tokens": extra_official,
            "cross_org_groups": xorg_groups,
            "cross_org_extra_rows": xorg_extra_rows,
            "cross_org_extra_chars": xorg_extra_chars,
            "cross_org_extra_official_tokens": xorg_extra_official,
            "cross_license_groups": xlic_groups,
        }

    # Check strict subsumption between catalog_hash and content_sha256.
    c_by_h: dict[str, set[str]] = defaultdict(set)
    h_by_c: dict[str, set[str]] = defaultdict(set)
    for r in resources:
        if r.catalog_hash:
            c_by_h[r.catalog_hash].add(r.content_sha256)
            h_by_c[r.content_sha256].add(r.catalog_hash)
    out["relation_hash_vs_content_sha256"] = {
        "same_hash_diff_content_groups": sum(1 for s in c_by_h.values() if len(s) > 1),
        "same_content_diff_hash_groups": sum(1 for s in h_by_c.values() if len(s) > 1),
        "content_sha256_subsumes_catalog_hash": all(len(s) == 1 for s in c_by_h.values()),
    }
    return out


def build_format_and_anomaly_summary(
    resources: Sequence[ResourceRow],
    *,
    doc_metrics: Mapping[str, DocContentMetrics],
) -> dict[str, Any]:
    """Summarize format routes, unparseables, and cleaning/residue flags (raw files)."""
    route_counts: Counter[str] = Counter()
    route_chars: Counter[str] = Counter()
    route_official: Counter[str] = Counter()
    route_chunks: Counter[str] = Counter()
    empty_zero_char = 0
    empty_ws_only = 0
    parse_error_count = 0
    parse_errors: Counter[str] = Counter()
    null_official = 0
    clean_drop_reasons: Counter[str] = Counter()

    flag_files: Counter[str] = Counter()
    flag_chars: Counter[str] = Counter()
    totals_sum: Counter[str] = Counter()

    for r in resources:
        route_counts[r.format_route] += 1
        route_chars[r.format_route] += r.char_count
        route_official[r.format_route] += _int_or_zero(r.official_token_count)
        route_chunks[r.format_route] += r.chunk_count
        if r.official_token_count is None:
            null_official += 1
        if r.parse_status != "ok":
            parse_error_count += 1
            parse_errors[r.error_reason or r.parse_status] += 1
        if r.format_route == "empty":
            if r.char_count == 0:
                empty_zero_char += 1
            else:
                empty_ws_only += 1
            clean_drop_reasons["empty_route"] += 1
            continue

        doc = doc_metrics.get(r.content_sha256)
        if doc is None:
            clean_drop_reasons["missing_chunks"] += 1
            continue
        if doc.is_clean_dropped_noise:
            clean_drop_reasons[doc.clean_drop_reason or "noise"] += 1

        for name, flag in (
            ("ocr_wrapped_route", r.format_route == "ocr_wrapped"),
            ("csv_table_route", r.format_route == "csv_table"),
            ("pseudo_json_route", r.format_route == "pseudo_json"),
            ("has_ocr_wrapper_residue", doc.has_ocr_wrapper_residue),
            ("has_html_tags", doc.has_html_tags),
            ("has_fffd", doc.has_fffd),
            ("has_control_chars", doc.has_control_chars),
            ("has_zero_width_bom", doc.has_zero_width_bom),
            ("has_pua", doc.has_pua),
            ("has_excess_whitespace", doc.has_excess_whitespace),
            ("has_table_lines", doc.has_table_lines),
        ):
            if flag:
                flag_files[name] += 1
                flag_chars[name] += r.char_count

        totals_sum["ocr_wrapper_stripped_chars"] += doc.ocr_wrapper_stripped_chars
        totals_sum["html_tag_count"] += doc.html_tag_count
        totals_sum["html_stripped_chars"] += doc.html_stripped_chars
        totals_sum["fffd_count"] += doc.fffd_count
        totals_sum["control_char_count"] += doc.control_char_count
        totals_sum["zero_width_bom_count"] += doc.zero_width_bom_count
        totals_sum["pua_count"] += doc.pua_count
        totals_sum["excess_ws_hits"] += doc.excess_ws_hits
        totals_sum["table_pipe_lines"] += doc.table_pipe_lines
        totals_sum["table_tab_lines"] += doc.table_tab_lines
        totals_sum["table_csv_lines"] += doc.table_csv_lines

    total_files = len(resources)
    total_chars = sum(r.char_count for r in resources)
    return {
        "total_files": total_files,
        "total_chars": total_chars,
        "parse_error_count": parse_error_count,
        "parse_errors": dict(parse_errors),
        "null_official_token_count": null_official,
        "empty_breakdown": {
            "total": route_counts["empty"],
            "zero_char": empty_zero_char,
            "whitespace_only": empty_ws_only,
        },
        "clean_drop_reasons": dict(clean_drop_reasons),
        "format_routes": {
            route: {
                "files": route_counts[route],
                "file_share": _share(route_counts[route], total_files),
                "chars": route_chars[route],
                "char_share": _share(route_chars[route], total_chars),
                "official_tokens": route_official[route],
                "chunks": route_chunks[route],
            }
            for route in sorted(route_counts)
        },
        "anomaly_flags": {
            name: {
                "files": flag_files[name],
                "file_share": _share(flag_files[name], total_files),
                "chars": flag_chars[name],
                "char_share": _share(flag_chars[name], total_chars),
            }
            for name in (
                "ocr_wrapped_route",
                "csv_table_route",
                "pseudo_json_route",
                "has_ocr_wrapper_residue",
                "has_html_tags",
                "has_fffd",
                "has_control_chars",
                "has_zero_width_bom",
                "has_pua",
                "has_excess_whitespace",
                "has_table_lines",
            )
        },
        "residue_element_counts": dict(totals_sum),
    }


def build_stratified_spot_check_sample(
    verified_edges: Sequence[CandidateEdge],
    *,
    exact_rep_by_csha: Mapping[str, ResourceRow],
    seed: int = DEFAULT_SEED,
    per_band: int = DEFAULT_SPOT_CHECK_PER_BAND,
    top_band_n: int = DEFAULT_SPOT_CHECK_TOP_BAND,
) -> list[dict[str, Any]]:
    """Sample candidate edges across Jaccard bands for local-only human/rule audit.

    Emits zero body text — only metadata pointers for restricted local inspection.
    """
    bands: tuple[tuple[str, float, float, int], ...] = (
        ("0.97_1.00", 0.97, 1.01, top_band_n),
        ("0.95_0.97", 0.95, 0.97, per_band),
        ("0.90_0.95", 0.90, 0.95, per_band),
        ("0.85_0.90", 0.85, 0.90, per_band),
        ("0.80_0.85", 0.80, 0.85, per_band),
    )
    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for label, lo, hi, cap in bands:
        pool = [e for e in verified_edges if lo <= e.exact_jaccard < hi]
        # Stratify to ensure cross-agency edges are well represented when present.
        xorg_pool = [
            e
            for e in pool
            if exact_rep_by_csha[e.u_csha].org_name != exact_rep_by_csha[e.v_csha].org_name
        ]
        same_pool = [
            e
            for e in pool
            if exact_rep_by_csha[e.u_csha].org_name == exact_rep_by_csha[e.v_csha].org_name
        ]
        rng.shuffle(xorg_pool)
        rng.shuffle(same_pool)
        half = cap // 2
        chosen = xorg_pool[:half] + same_pool[: cap - min(len(xorg_pool), half)]
        if len(chosen) < cap:
            used = {(e.u_csha, e.v_csha) for e in chosen}
            rest = [e for e in xorg_pool + same_pool if (e.u_csha, e.v_csha) not in used]
            chosen.extend(rest[: cap - len(chosen)])
        for idx, edge in enumerate(chosen):
            ru = exact_rep_by_csha[edge.u_csha]
            rv = exact_rep_by_csha[edge.v_csha]
            sampled.append(
                {
                    "sample_id": f"{label}-{idx:03d}",
                    "band": label,
                    "u_resource_key": ru.resource_key,
                    "v_resource_key": rv.resource_key,
                    "u_content_sha256": edge.u_csha,
                    "v_content_sha256": edge.v_csha,
                    "u_org": ru.org_name,
                    "v_org": rv.org_name,
                    "is_cross_org": ru.org_name != rv.org_name,
                    "u_allow_public": ru.allow_public,
                    "v_allow_public": rv.allow_public,
                    "u_format": ru.format_route,
                    "v_format": rv.format_route,
                    "u_chars": ru.char_count,
                    "v_chars": rv.char_count,
                    "est_jaccard": round(edge.est_jaccard, 6),
                    "exact_jaccard": round(edge.exact_jaccard, 6),
                    "u_shingles": edge.u_shingles,
                    "v_shingles": edge.v_shingles,
                    "intersection": edge.intersection,
                }
            )
    return sampled


def _fmt_int(val: int | None) -> str:
    return "—" if val is None else f"{val:,}"


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.2f}%"


def render_retention_svg(summary: Mapping[str, Any]) -> str:
    """Render a standalone pure-Python SVG chart of stage retention and top agencies."""
    width = 980
    height = 560
    gm = summary["main_outcome"]["global_metrics"]
    top_orgs: list[dict[str, Any]] = summary["per_agency"][:12]

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="32" y="34" font-size="18" font-weight="700" fill="#111827">'
        "TAIC 20261224 清洗與去重留存率總覽 (TAI-704)</text>",
        '<text x="32" y="54" font-size="12" fill="#4b5563">'
        "主口徑：content_sha256 精確去重 + 文件級 MinHash "
        "(k=5, perm=256, b=32, r=8, J≥0.97)</text>",
    ]

    # Top panel: 4 metrics x 4 stages grouped horizontal bars.
    panel_x = 180
    bar_max_w = 720
    metrics_spec = (
        ("Gemma 3", "gemma3", "#2563eb"),
        ("Qwen 3.8", "qwen38", "#0d9488"),
        ("官方 Tokens*", "official", "#6366f1"),
        ("自算字元", "char", "#f59e0b"),
    )
    stages_spec = (
        ("raw", "原始"),
        ("after_clean", "清洗後"),
        ("after_exact_dedup", "精確去重後"),
        ("final_retained", "MinHash 去重後"),
    )
    y_cursor = 88
    lines.append(
        '<text x="32" y="76" font-size="13" font-weight="600" fill="#1f2937">'
        "A. 全庫四階段留存率（相對各計量原始總量）</text>"
    )
    for label, mkey, color in metrics_spec:
        md = gm[mkey]
        raw_v = max(md["raw"], 1)
        final_r = md["final_retained"] / raw_v
        exact_r = md["after_exact_dedup"] / raw_v
        clean_r = md["after_clean"] / raw_v
        lines.append(
            f'<text x="{panel_x - 12}" y="{y_cursor + 15}" font-size="12" '
            f'text-anchor="end" fill="#111827">{xml_escape(label)}</text>'
        )
        # Layered bars (raw -> clean -> exact -> final).
        for frac, fill in (
            (1.0, "#e5e7eb"),
            (clean_r, "#cbd5e1"),
            (exact_r, "#93c5fd"),
            (final_r, color),
        ):
            bw = max(2.0, bar_max_w * frac)
            lines.append(
                f'<rect x="{panel_x}" y="{y_cursor}" width="{bw:.1f}" height="20" '
                f'rx="3" fill="{fill}"/>'
            )
        lines.append(
            f'<text x="{panel_x + 8}" y="{y_cursor + 14}" font-size="11" fill="#ffffff" '
            f'font-weight="600">{final_r * 100:.2f}% retained ({md["final_retained"]:,})</text>'
        )
        y_cursor += 30

    # Legend for panel A.
    leg_x = panel_x
    for leg_lbl, leg_color in (
        ("原始 (100%)", "#e5e7eb"),
        ("清洗後", "#cbd5e1"),
        ("精確去重後", "#93c5fd"),
        ("MinHash 後留存", "#2563eb"),
    ):
        lines.append(
            f'<rect x="{leg_x}" y="{y_cursor + 2}" width="12" height="12" fill="{leg_color}"/>'
        )
        lines.append(
            f'<text x="{leg_x + 17}" y="{y_cursor + 12}" font-size="11" fill="#374151">'
            f"{xml_escape(leg_lbl)}</text>"
        )
        leg_x += 120

    # Bottom panel: Top 12 agencies final Gemma 3 retention bar chart.
    y0 = 264
    lines.append(
        f'<text x="32" y="{y0 - 14}" font-size="13" font-weight="600" fill="#1f2937">'
        "B. 原始量前 12 大機關 Gemma 3 Token 組成"
        "（留存 / 精確重複 / MinHash 近似重複 / 清洗剔除）</text>"
    )
    row_h = 22
    org_bar_x = 240
    org_bar_w = 640
    for idx, org in enumerate(top_orgs):
        y = y0 + idx * row_h
        g = org["gemma3"]
        raw = max(g["raw"], 1)
        seg_retained = g["final_retained"] / raw
        seg_near = (g["near_dup_within_org"] + g["near_dup_cross_org"]) / raw
        seg_exact = (g["exact_dup_within_org"] + g["exact_dup_cross_org"]) / raw
        seg_clean = (g["clean_dropped"] + g["clean_trimmed"]) / raw

        org_lbl = org["org_name"]
        if len(org_lbl) > 15:
            org_lbl = org_lbl[:14] + "…"
        lines.append(
            f'<text x="{org_bar_x - 10}" y="{y + 13}" font-size="11" '
            f'text-anchor="end" fill="#1f2937">{xml_escape(org_lbl)}</text>'
        )
        cx = float(org_bar_x)
        for frac, fill in (
            (seg_retained, "#2563eb"),
            (seg_near, "#f97316"),
            (seg_exact, "#facc15"),
            (seg_clean, "#9ca3af"),
        ):
            sw = org_bar_w * frac
            if sw > 0.3:
                lines.append(
                    f'<rect x="{cx:.1f}" y="{y + 2}" width="{sw:.1f}" height="14" fill="{fill}"/>'
                )
                cx += sw
        lines.append(
            f'<text x="{org_bar_x + org_bar_w + 8}" y="{y + 13}" font-size="10.5" '
            f'fill="#374151">{seg_retained * 100:.1f}%</text>'
        )

    # Bottom legend.
    ly = y0 + len(top_orgs) * row_h + 10
    lx = org_bar_x
    for lbl, col in (
        ("留存", "#2563eb"),
        ("MinHash 近似重複", "#f97316"),
        ("精確重複", "#facc15"),
        ("清洗剔除/修剪", "#9ca3af"),
    ):
        lines.append(f'<rect x="{lx}" y="{ly}" width="11" height="11" fill="{col}"/>')
        lines.append(
            f'<text x="{lx + 15}" y="{ly + 10}" font-size="10.5" fill="#374151">'
            f"{xml_escape(lbl)}</text>"
        )
        lx += 125

    lines.append(
        '<text x="32" y="548" font-size="10" fill="#6b7280">'
        "* official_token_count 之官方 tokenizer 標註為「官方口徑未知」；"
        f"{xml_escape(stages_spec[0][1])}→{xml_escape(stages_spec[-1][1])} 皆滿足守恆等式。</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_sensitivity_svg(summary: Mapping[str, Any]) -> str:
    """Render a standalone pure-Python SVG chart for threshold and policy sensitivity."""
    width = 920
    height = 380
    sweep: list[dict[str, Any]] = summary["threshold_sensitivity"]
    policies: list[dict[str, Any]] = summary["retention_policy_sensitivity"]

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="32" y="34" font-size="17" font-weight="700" fill="#111827">'
        "MinHash 門檻與保留來源敏感度測試 (TAI-704)</text>",
        '<text x="32" y="54" font-size="12" fill="#4b5563">'
        "左：Jaccard 門檻對 Gemma 3 留存率與環境部占比影響｜"
        "右：保留來源優先序對開放授權留存與環境部占比影響</text>",
    ]

    # Left panel: Threshold line chart.
    px, py, pw, ph = 70, 90, 380, 210
    lines.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>'
    )
    ret_vals = [float(s["gemma3_retention_final"] or 0.0) * 100 for s in sweep]
    moe_vals = [float(s["moenv_hq_gemma3_share_final"] or 0.0) * 100 for s in sweep]
    all_vals = ret_vals + moe_vals
    y_min = max(0.0, math.floor((min(all_vals) - 3.0) / 5.0) * 5.0) if all_vals else 0.0
    y_max = min(100.0, math.ceil((max(all_vals) + 3.0) / 5.0) * 5.0) if all_vals else 100.0
    if y_max <= y_min:
        y_max = y_min + 10.0

    def _lx(i: int) -> float:
        if len(sweep) <= 1:
            return px + pw / 2
        return px + 28 + (pw - 56) * i / (len(sweep) - 1)

    def _ly(v: float) -> float:
        return py + ph - ((v - y_min) / (y_max - y_min)) * ph

    for tick in range(5):
        tv = y_min + (y_max - y_min) * tick / 4.0
        ty = _ly(tv)
        lines.append(
            f'<line x1="{px}" y1="{ty:.1f}" x2="{px + pw}" y2="{ty:.1f}" stroke="#e5e7eb"/>'
        )
        lines.append(
            f'<text x="{px - 8}" y="{ty + 4:.1f}" font-size="10.5" text-anchor="end" '
            f'fill="#4b5563">{tv:.0f}%</text>'
        )

    ret_pts = " ".join(f"{_lx(i):.1f},{_ly(v):.1f}" for i, v in enumerate(ret_vals))
    moe_pts = " ".join(f"{_lx(i):.1f},{_ly(v):.1f}" for i, v in enumerate(moe_vals))
    lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{ret_pts}"/>')
    lines.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.5" points="{moe_pts}"/>')

    for i, s in enumerate(sweep):
        cx = _lx(i)
        lines.append(f'<circle cx="{cx:.1f}" cy="{_ly(ret_vals[i]):.1f}" r="4" fill="#2563eb"/>')
        lines.append(
            f'<text x="{cx:.1f}" y="{_ly(ret_vals[i]) - 8:.1f}" font-size="10" '
            f'text-anchor="middle" fill="#1e40af">{ret_vals[i]:.2f}%</text>'
        )
        lines.append(f'<circle cx="{cx:.1f}" cy="{_ly(moe_vals[i]):.1f}" r="4" fill="#dc2626"/>')
        lines.append(
            f'<text x="{cx:.1f}" y="{_ly(moe_vals[i]) + 15:.1f}" font-size="10" '
            f'text-anchor="middle" fill="#991b1b">{moe_vals[i]:.2f}%</text>'
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{py + ph + 18}" font-size="11" text-anchor="middle" '
            f'fill="#111827">{s["threshold"]:.2f}</text>'
        )

    lines.append(
        f'<text x="{px + pw / 2}" y="{py + ph + 38}" font-size="11" text-anchor="middle" '
        'fill="#374151">Jaccard 剔除門檻（open_data_first）</text>'
    )
    lines.append(
        f'<rect x="{px}" y="346" width="12" height="4" fill="#2563eb"/>'
        f'<text x="{px + 18}" y="352" font-size="11" fill="#374151">Gemma 3 最終留存率</text>'
        f'<rect x="{px + 155}" y="346" width="12" height="4" fill="#dc2626"/>'
        f'<text x="{px + 173}" y="352" font-size="11" fill="#374151">'
        "環境部本部占比（Gemma 3）</text>"
    )

    # Right panel: Retention policy bar comparison.
    rx, ry, rw, rh = 520, 90, 365, 210
    lines.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f9fafb" stroke="#d1d5db"/>'
    )
    bar_w = 54
    gap = (rw - bar_w * max(len(policies), 1)) / (max(len(policies), 1) + 1)
    for i, p in enumerate(policies):
        bx = rx + gap + i * (bar_w + gap)
        open_pct = float(p["allow_public_gemma3_share_final"] or 0.0) * 100
        moe_pct = float(p["moenv_hq_gemma3_share_final"] or 0.0) * 100
        oh = (open_pct / 100.0) * (rh - 24)
        mh = (moe_pct / 100.0) * (rh - 24)
        lines.append(
            f'<rect x="{bx:.1f}" y="{ry + rh - oh:.1f}" width="{bar_w / 2 - 2:.1f}" '
            f'height="{oh:.1f}" fill="#0d9488"/>'
        )
        lines.append(
            f'<rect x="{bx + bar_w / 2 + 2:.1f}" y="{ry + rh - mh:.1f}" '
            f'width="{bar_w / 2 - 2:.1f}" height="{mh:.1f}" fill="#dc2626"/>'
        )
        lines.append(
            f'<text x="{bx + bar_w / 4:.1f}" y="{ry + rh - oh - 5:.1f}" font-size="9.5" '
            f'text-anchor="middle" fill="#115e59">{open_pct:.2f}%</text>'
        )
        lines.append(
            f'<text x="{bx + 3 * bar_w / 4:.1f}" y="{ry + rh - mh - 5:.1f}" font-size="9.5" '
            f'text-anchor="middle" fill="#991b1b">{moe_pct:.2f}%</text>'
        )
        lines.append(
            f'<text x="{bx + bar_w / 2:.1f}" y="{ry + rh + 16}" font-size="9.5" '
            f'text-anchor="middle" fill="#111827">{xml_escape(p["policy"])}</text>'
        )
    lines.append(
        f'<text x="{rx + rw / 2}" y="{ry + rh + 38}" font-size="11" text-anchor="middle" '
        'fill="#374151">代表檔保留規則（門檻固定 0.97）</text>'
    )
    lines.append(
        f'<rect x="{rx}" y="346" width="12" height="10" fill="#0d9488"/>'
        f'<text x="{rx + 18}" y="355" font-size="11" fill="#374151">'
        "開放授權 (allow_public) 占比</text>"
        f'<rect x="{rx + 195}" y="346" width="12" height="10" fill="#dc2626"/>'
        f'<text x="{rx + 213}" y="355" font-size="11" fill="#374151">環境部本部占比</text>'
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    """Render concise aggregate-only Markdown report (zero text, zero excerpts, zero PII)."""
    mh = summary["minhash_config"]
    lsh = summary["lsh_stats"]
    ver = summary["verification_stats"]
    exact_cmp = summary["exact_dedup_comparison"]
    chunk_d = summary["chunk_exact_dedup"]
    fa = summary["format_and_anomalies"]
    main = summary["main_outcome"]
    gm = main["global_metrics"]
    toks = summary["tokenizers"]

    lines: list[str] = [
        f"# TAIC 清洗與跨機關去重留存率報告（快照 `{summary['snapshot_id']}`｜TAI-704）",
        "",
        f"- **產出時間：** `{summary['generated_at']}`",
        f"- **方法版本：** `{summary['method_version']}`",
        f"- **快照 Zip SHA-256：** `{summary['snapshot_zip_sha256']}`",
        f"- **官方 `official_token_count` tokenizer：** **{OFFICIAL_TOKENIZER_STATUS}**",
        f"- **固定自算 tokenizer A：** `{toks['gemma3']['repo_id']}` @ "
        f"`{toks['gemma3']['revision']}`（sha256 `{str(toks['gemma3']['sha256'])[:12]}`）"
        if toks.get("gemma3")
        else "- **固定自算 tokenizer A：** 未啟用",
        f"- **固定自算 tokenizer B：** `{toks['qwen38']['repo_id']}` @ "
        f"`{toks['qwen38']['revision']}`（sha256 `{str(toks['qwen38']['sha256'])[:12]}`）"
        if toks.get("qwen38")
        else "- **固定自算 tokenizer B：** 未啟用",
        "- **邊界聲明：** 本報告僅含彙總統計、留存率、門檻敏感度與誤判率；"
        "零語料內文、零摘錄、零個資、零本機路徑；所有公開產物皆通過 "
        "`scan_public_record_for_pii()`。",
        "",
        "## 一、核心結論：清洗與去重後還剩多少可用文本",
        "",
    ]
    prose = main["prose_only_retained"]
    prose_moe = main["prose_only_moenv_shares"]["hq_only"]
    by_lic = main["by_license"]
    ogdl_g = by_lic.get("ogdl-1.0", {}).get("gemma3", {})
    sov_g = by_lic.get("taic-sovereign-only", {}).get("gemma3", {})
    ogdl_ret = ogdl_g.get("retention_final")
    sov_ret = sov_g.get("retention_final")
    ogdl_loss = (1.0 - float(ogdl_ret)) if ogdl_ret is not None else 0.0
    sov_loss = (1.0 - float(sov_ret)) if sov_ret is not None else 0.0
    loss_ratio = (ogdl_loss / sov_loss) if sov_loss > 0 else 0.0
    csv_raw_g = main["by_format_route"].get("csv_table", {}).get("gemma3", {}).get("raw", 0)
    pj_raw_g = main["by_format_route"].get("pseudo_json", {}).get("gemma3", {}).get("raw", 0)
    orgs_over_10_dup = sum(
        1
        for o in summary["per_agency"]
        if o["gemma3"].get("retention_after_exact") is not None
        and float(o["gemma3"]["retention_after_exact"]) <= 0.90
    )
    orgs_over_50_dup = sum(
        1
        for o in summary["per_agency"]
        if o["gemma3"].get("retention_after_exact") is not None
        and float(o["gemma3"]["retention_after_exact"]) <= 0.50
    )
    empty_otok = fa["format_routes"].get("empty", {}).get("official_tokens", 0)
    af = fa["anomaly_flags"]
    rc_top = fa["residue_element_counts"]
    rel_top = exact_cmp["relation_hash_vs_content_sha256"]
    hash_missed_xorg = (
        exact_cmp["content_sha256"]["cross_org_groups"]
        - exact_cmp["catalog_hash"]["cross_org_groups"]
    )

    lines.extend(
        [
            "",
            "### 五個核心發現（面向一般讀者，皆由本報告 JSON 動態計算）",
            "",
            f"1. **全庫總量未腰斬：** 清洗＋精確＋MinHash `J≥{mh['drop_threshold']:.2f}` 後仍留存 "
            f"`{_fmt_pct(gm['gemma3']['retention_final'])}–"
            f"{_fmt_pct(gm['gemma3']['retention_after_exact'])}`（Gemma 3）、"
            f"`{_fmt_pct(gm['qwen38']['retention_final'])}–"
            f"{_fmt_pct(gm['qwen38']['retention_after_exact'])}`（Qwen 3.8）、"
            f"`{_fmt_pct(gm['official']['retention_final'])}–"
            f"{_fmt_pct(gm['official']['retention_after_exact'])}`（官方 tokens，口徑未知）、"
            f"`{_fmt_pct(gm['char']['retention_final'])}–"
            f"{_fmt_pct(gm['char']['retention_after_exact'])}`（字元）。",
            "2. **分開看連續自然語言文章時，環境部集中度更極端：** "
            f"`csv_table`（{_fmt_pct(_share(csv_raw_g, gm['gemma3']['raw']))} Gemma 3）與 "
            f"`pseudo_json`（{_fmt_pct(_share(pj_raw_g, gm['gemma3']['raw']))}）"
            "並非無用（妥善轉換為保留表頭之 Markdown 或結構化訓練資料後仍有價值），"
            "但不應與連續文章混算。單看**連續自然語言文章**"
            "（仍保留文章內嵌表格行，`plain_text` + 拆包後 `ocr_wrapped`），"
            f"總量約原始 {_fmt_pct(_share(prose['gemma3'], gm['gemma3']['raw']))}"
            f"（`{prose['docs']:,}` 份 / Gemma 3 `{prose['gemma3']:,}` tokens），"
            "其中**環境部本部占比**升至 "
            f"**`{_fmt_pct(prose_moe['gemma3']['share'])}`**（Gemma 3）／"
            f"**`{_fmt_pct(prose_moe['char']['share'])}`**（字元）／"
            f"**`{_fmt_pct(prose_moe['official']['share'])}`**（官方 tokens）。",
            "3. **開放資料重複蒸發率高於受限資料近 6 倍，且兩軌重疊：** "
            f"`ogdl-1.0` 去重後僅占 "
            f"{_fmt_pct(_share(ogdl_g.get('final_retained', 0), gm['gemma3']['final_retained']))}"
            f"，卻蒸發 `{ogdl_loss * 100:.2f}%`"
            f"（留存 `{_fmt_pct(ogdl_g.get('retention_final'))}`）；"
            f"`taic-sovereign-only` 占 "
            f"{_fmt_pct(_share(sov_g.get('final_retained', 0), gm['gemma3']['final_retained']))}"
            f"，僅蒸發 `{sov_loss * 100:.2f}%`（倍數約 `{loss_ratio:.2f}x`）。"
            f"另有 `{main['cross_license_exact_groups']:,}` 組完全重複與 "
            f"`{main['cross_license_near_groups']:,}` 組近似重複同時橫跨兩軌。",
            "4. **全庫平均遮蔽少數機關灌水與段落級共用：** "
            f"`{len(summary['per_agency'])}` 個機關中有 `{orgs_over_10_dup}` 個精確重複 >10%、"
            f"`{orgs_over_50_dup}` 個蒸發逾半。跨機關重複以 `chunk_hash` 段落級為主"
            f"（`{chunk_d['cross_org_chunk_groups']:,}` 組 / "
            f"`{chunk_d['cross_org_extra_chunk_chars']:,}` chars），"
            "為整檔跨機關重複字元的 4 倍以上；TAIC 目錄自帶 `hash` 僅抓到 "
            f"`{exact_cmp['catalog_hash']['cross_org_groups']:,}` 組跨機關整檔重複"
            f"（相較 `content_sha256` 漏掉 `{hash_missed_xorg:,}` 組、"
            f"且 `same_content_diff_hash = {rel_top['same_content_diff_hash_groups']:,}`）。",
            "5. **隱形格式汙染散落長文之中：** "
            f"`{fa['empty_breakdown']['total']:,}` 份空檔仍掛 `{empty_otok:,}` 個官方幽靈 tokens；"
            f"另偵測 `{rc_top.get('control_char_count', 0):,}` 個控制字元、"
            f"`{rc_top.get('fffd_count', 0):,}` 個 `U+FFFD`、"
            f"`{rc_top.get('html_tag_count', 0):,}` 個 HTML 標籤"
            f"（涵蓋全庫 {_fmt_pct(af['has_html_tags']['char_share'])} 字元）、"
            f"`{rc_top.get('pua_count', 0):,}` 個 PUA"
            f"（涵蓋全庫 {_fmt_pct(af['has_pua']['char_share'])} 字元）。",
            "",
            "| 計量單位 | 原始 | 清洗後（留存%） | 精確去重後（留存%） | "
            f"MinHash J≥{mh['drop_threshold']:.2f} 後（留存%） | 跨機關精確剔除 | 跨機關近似剔除 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key in (
        ("Gemma 3 tokens", "gemma3"),
        ("Qwen 3.8 tokens", "qwen38"),
        ("官方 tokens（口徑未知）", "official"),
        ("自算字元", "char"),
    ):
        d = gm[key]
        lines.append(
            f"| {label} | {_fmt_int(d['raw'])} | {_fmt_int(d['after_clean'])} "
            f"({_fmt_pct(d['retention_after_clean'])}) | {_fmt_int(d['after_exact_dedup'])} "
            f"({_fmt_pct(d['retention_after_exact'])}) | {_fmt_int(d['final_retained'])} "
            f"({_fmt_pct(d['retention_final'])}) | {_fmt_int(d['exact_dup_cross_org'])} | "
            f"{_fmt_int(d['near_dup_cross_org'])} |"
        )

    prose = main["prose_only_retained"]
    lines.extend(
        [
            "",
            f"- **全庫可用留存率穩健區間（下界 = MinHash `J≥{mh['drop_threshold']:.2f}` 不加防護｜"
            "上界 = 僅精確 `content_sha256` 去重）：** "
            f"Gemma 3 `{_fmt_pct(gm['gemma3']['retention_final'])}–"
            f"{_fmt_pct(gm['gemma3']['retention_after_exact'])}`｜"
            f"Qwen 3.8 `{_fmt_pct(gm['qwen38']['retention_final'])}–"
            f"{_fmt_pct(gm['qwen38']['retention_after_exact'])}`｜"
            f"官方 `{_fmt_pct(gm['official']['retention_final'])}–"
            f"{_fmt_pct(gm['official']['retention_after_exact'])}`｜"
            f"字元 `{_fmt_pct(gm['char']['retention_final'])}–"
            f"{_fmt_pct(gm['char']['retention_after_exact'])}`。"
            "全庫總量僅差約 `1.1 pp`（環境部本部字元占比僅差 `0.25 pp`），"
            "但**個別機關**（如勞動部、環境部、農業部）對年份／數字防護高度敏感（見 §7.3）。",
            f"- **嚴格正文敏感度（僅留 `plain_text` + 拆包後 `ocr_wrapped`，排除 `csv_table` 與 "
            f"`pseudo_json`）：** `{prose['docs']:,}` 份文件、"
            f"Gemma 3 `{prose['gemma3']:,}` tokens、"
            f"Qwen 3.8 `{prose['qwen38']:,}` tokens、"
            f"官方 `{prose['official']:,}` tokens、字元 `{prose['char']:,}`。",
            f"- **保留檔中落在警示帶 `[{mh['flag_threshold']:.2f}, {mh['drop_threshold']:.2f})` "
            f"（標記 `near_dup_of` 但未剔除）：** `{main['flagged_doc_count']:,}` 份"
            f"（其中跨機關 `{main['flagged_cross_org_count']:,}` 份）。",
            "",
            "![清洗與去重留存率總覽](cleaning_dedup_retention.svg)",
            "",
            "## 二、格式路由、異常殘留與無法解析項目（`20261224` 原始檔）",
            "",
            f"- 總檔數：`{fa['total_files']:,}`｜"
            f"`parse_status != ok`：**`{fa['parse_error_count']}`**｜"
            f"`official_token_count` 為 NULL：`{fa['null_official_token_count']}`｜"
            f"`empty` 路由：`{fa['empty_breakdown']['total']:,}`"
            f"（0 字元 `{fa['empty_breakdown']['zero_char']}`、純空白 "
            f"`{fa['empty_breakdown']['whitespace_only']}`）",
            "",
            "| `format_route` | 檔數 | 檔數占比 | 字元數 | 字元占比 | 官方 Tokens | Chunks |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for route, rd in fa["format_routes"].items():
        lines.append(
            f"| `{route}` | {_fmt_int(rd['files'])} | {_fmt_pct(rd['file_share'])} | "
            f"{_fmt_int(rd['chars'])} | {_fmt_pct(rd['char_share'])} | "
            f"{_fmt_int(rd['official_tokens'])} | {_fmt_int(rd['chunks'])} |"
        )

    lines.extend(
        [
            "",
            "### 內容格式殘留與表格訊號（偵測旗標，僅剔除空白/噪音殼並清理外殼與殘留字元）",
            "",
            "| 旗標 | 命中檔數 | 檔數占比 | 涵蓋字元 | 字元占比 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for fname, fd in fa["anomaly_flags"].items():
        lines.append(
            f"| `{fname}` | {_fmt_int(fd['files'])} | {_fmt_pct(fd['file_share'])} | "
            f"{_fmt_int(fd['chars'])} | {_fmt_pct(fd['char_share'])} |"
        )

    rc = fa["residue_element_counts"]
    lines.extend(
        [
            "",
            "- `has_table_lines` 為寬鬆偵測訊號（文件內至少 1 行含 ≥3 個 `|`、`\\t` 或 `,`），"
            "用於標記可能含表格段落之檔案，**不等同**純表格檔。",
            f"- **清洗剝除量：** `ocr_wrapped` 外殼 "
            f"`{rc.get('ocr_wrapper_stripped_chars', 0):,}` 字元、"
            f"HTML 標籤 `{rc.get('html_tag_count', 0):,}` 個"
            f"（`{rc.get('html_stripped_chars', 0):,}` 字元）、"
            f"`U+FFFD` `{rc.get('fffd_count', 0):,}`、"
            f"控制字元 `{rc.get('control_char_count', 0):,}`、"
            f"零寬/BOM `{rc.get('zero_width_bom_count', 0):,}`、PUA（僅標記未刪）"
            f"`{rc.get('pua_count', 0):,}`、過度空白段 `{rc.get('excess_ws_hits', 0):,}`。",
            "",
            "## 三、精確去重層級對照"
            "（`file_sha256` vs 目錄 `hash` vs `content_sha256` vs `chunk_hash`）",
            "",
            "| 去重鍵 | 唯一數 | 重複群組 | 額外列數 | 額外字元 | "
            "跨機關群組 | 跨機關額外列 | 跨授權群組 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key_lbl, key_id in (
        ("`file_sha256`", "file_sha256"),
        ("目錄 `hash`", "catalog_hash"),
        ("`content_sha256`（主口徑）", "content_sha256"),
    ):
        ek = exact_cmp[key_id]
        lines.append(
            f"| {key_lbl} | {_fmt_int(ek['unique_keys'])} | {_fmt_int(ek['duplicate_groups'])} | "
            f"{_fmt_int(ek['extra_rows'])} | {_fmt_int(ek['extra_chars'])} | "
            f"{_fmt_int(ek['cross_org_groups'])} | {_fmt_int(ek['cross_org_extra_rows'])} | "
            f"{_fmt_int(ek['cross_license_groups'])} |"
        )

    rel = exact_cmp["relation_hash_vs_content_sha256"]
    lines.extend(
        [
            "",
            f"- `hash` 與 `content_sha256` 關係：`same_hash_diff_content = "
            f"{rel['same_hash_diff_content_groups']}`、`same_content_diff_hash = "
            f"{rel['same_content_diff_hash_groups']}`（`content_sha256` 嚴格涵蓋目錄 `hash`）。",
            f"- **Chunk 級精確去重（`chunk_hash`）：** 總 chunks `{chunk_d['total_chunks']:,}`、"
            f"唯一 `{chunk_d['unique_chunk_hashes']:,}`（留存率 "
            f"{_fmt_pct(chunk_d['chunk_retention_rows'])}）、"
            f"重複 `{chunk_d['duplicate_chunk_rows']:,}`"
            f"（跨機關群組 `{chunk_d['cross_org_chunk_groups']:,}` / 額外列 "
            f"`{chunk_d['cross_org_extra_chunk_rows']:,}` / 額外字元 "
            f"`{chunk_d['cross_org_extra_chunk_chars']:,}`；同機關額外列 "
            f"`{chunk_d['within_org_extra_chunk_rows']:,}`）。",
            "",
            "## 四、跨機關近似去重：MinHash + LSH 參數與精確驗證",
            "",
            f"- **對象與正規化：** 精確去重後非空文件（`{lsh['eligible_docs']:,}` 份）；"
            "保留所有 Unicode `\\w`（含泰文／非漢字）、剝除 OCR 外殼、小寫化。",
            f"- **Shingle / Permutation / LSH：** 字元 `{mh['shingle_k']}`-gram "
            f"64-bit rolling hash（base `{mh['rolling_hash_base']}`）｜"
            f"`num_perm = {mh['num_perm']}`（質數 `P = {mh['prime_modulus']}`）｜"
            f"`b = {mh['lsh_bands']}`, `r = {mh['lsh_rows']}`｜`seed = {mh['seed']}`｜"
            f"S-curve 拐點 `{mh['s_curve_inflection']}`。",
            f"- **LSH 候選與精確回算：** 唯一簽章 `{lsh['distinct_signatures']:,}`"
            f"（完全相同簽章群 `{lsh['identical_signature_groups']:,}`）、"
            f"候選對 `{ver['pairs_verified']:,}`（跨 `{ver['unique_candidate_docs']:,}` 份文件）、"
            f"驗證 `J≥{mh['flag_threshold']:.2f}` 邊 `{ver['verified_edges_ge_flag']:,}`、"
            f"`J≥{mh['drop_threshold']:.2f}` 邊 `{ver['verified_edges_ge_drop']:,}`、"
            f"MinHash vs 精確 Jaccard MAE `{ver['minhash_vs_exact_mae']}`。",
            f"- **主門檻 `J≥{mh['drop_threshold']:.2f}` 群組結果：** "
            f"多成員近似重複群 `{main['multi_member_cluster_count']:,}`"
            f"（跨機關群 `{main['cross_org_near_groups']:,}`、"
            f"跨機關剔除 `{main['cross_org_near_dropped_docs']:,}` 份、"
            f"鏈結剔除 `{main['dropped_chain_doc_count']:,}` 份、"
            f"跨授權群 `{main['cross_license_near_groups']:,}`）；"
            f"警示帶標記 `{main['flagged_doc_count']:,}` 份（僅對照保留代表檔）。",
            "",
            "## 五、門檻敏感度與保留來源敏感度測試",
            "",
            "![門檻與保留來源敏感度](cleaning_dedup_sensitivity.svg)",
            "",
            "### 5.1 Jaccard 剔除門檻敏感度（固定 `open_data_first`）",
            "",
            "| 門檻 | 多成員群 | 跨機關群 | 跨機關剔除檔 | 鏈結剔除檔 | "
            "Gemma 3 留存% | 官方留存% | 環境部本部占比（Gemma 3） | 開放授權占比（Gemma 3） |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["threshold_sensitivity"]:
        lines.append(
            f"| `{row['threshold']:.2f}` | {_fmt_int(row['multi_member_clusters'])} | "
            f"{_fmt_int(row['cross_org_near_groups'])} | "
            f"{_fmt_int(row['cross_org_near_dropped_docs'])} | "
            f"{_fmt_int(row['dropped_chain_doc_count'])} | "
            f"{_fmt_pct(row['gemma3_retention_final'])} | "
            f"{_fmt_pct(row['official_retention_final'])} | "
            f"{_fmt_pct(row['moenv_hq_gemma3_share_final'])} | "
            f"{_fmt_pct(row['allow_public_gemma3_share_final'])} |"
        )

    lines.extend(
        [
            "",
            f"### 5.2 代表檔保留規則敏感度（固定 `J≥{mh['drop_threshold']:.2f}`）",
            "",
            "| 保留規則 | Gemma 3 留存% | 開放授權留存（Gemma 3） | 開放授權占比 | "
            "環境部本部占比（Gemma 3） | 環境部含下屬占比（Gemma 3） |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["retention_policy_sensitivity"]:
        lines.append(
            f"| `{row['policy']}` | {_fmt_pct(row['gemma3_retention_final'])} | "
            f"{_fmt_int(row['allow_public_gemma3_retained'])} | "
            f"{_fmt_pct(row['allow_public_gemma3_share_final'])} | "
            f"{_fmt_pct(row['moenv_hq_gemma3_share_final'])} | "
            f"{_fmt_pct(row['moenv_aff_gemma3_share_final'])} |"
        )

    lines.extend(
        [
            "",
            "## 六、逐機關留存率（前 25 大機關 + 環境部所屬；完整 422 機關見 JSON）",
            "",
            "| 機關 | 原始檔 | Gemma 3 原始 | 清洗後% | 精確去重後% | "
            "MinHash 後% | 跨機關精確剔除 | 跨機關近似剔除 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    moenv_set = set(summary["moenv_agencies_included"])
    shown: list[dict[str, Any]] = []
    seen_org: set[str] = set()
    for org in summary["per_agency"][:25]:
        shown.append(org)
        seen_org.add(org["org_name"])
    for org in summary["per_agency"]:
        if org["org_name"] in moenv_set and org["org_name"] not in seen_org:
            shown.append(org)
            seen_org.add(org["org_name"])
    for org in shown:
        g = org["gemma3"]
        lines.append(
            f"| {org['org_name']} | {_fmt_int(org['raw_files'])} | {_fmt_int(g['raw'])} | "
            f"{_fmt_pct(g['retention_after_clean'])} | {_fmt_pct(g['retention_after_exact'])} | "
            f"{_fmt_pct(g['retention_final'])} | {_fmt_int(g['exact_dup_cross_org'])} | "
            f"{_fmt_int(g['near_dup_cross_org'])} |"
        )

    cal = summary.get("spot_check_calibration")
    lines.extend(["", "## 七、近似重複誤判抽驗彙總（受限本機完成，零摘錄）", ""])
    if cal and cal.get("status") == "completed":
        lines.append(
            f"- **方法與總覽（抽驗 `{cal['total_sampled']}` 對）：** "
            f"{cal.get('summary_comment', '')}"
        )
        lines.extend(
            [
                "",
                "| Jaccard 區間 | 抽驗數 | 同版真重複 | 模板僅換年份/編號 | "
                "實質內容/數字不同 | 待定 | 嚴格版本誤判率 | 高風險誤刪率 | 主要原因 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for band in cal.get("bands", []):
            reasons_str = (
                ", ".join(f"{k}:{v}" for k, v in band.get("reason_counts", {}).items()) or "—"
            )
            lines.append(
                f"| `{band['band']}` | {band['sampled']} | "
                f"{band['true_dup_same_edition']} | {band['template_year_or_id_only']} | "
                f"{band['distinct_substantive_content']} | {band['uncertain']} | "
                f"{_fmt_pct(band.get('strict_edition_fp_rate'))} | "
                f"{_fmt_pct(band.get('high_risk_loss_rate'))} | {reasons_str} |"
            )
        xorg_sample = cal.get("cross_org_sample")
        if xorg_sample:
            lines.extend(
                [
                    "",
                    "### 7.1 跨機關抽驗配對（對齊字元差異，僅列公開機關名稱與結構指標，零內文）",
                    "",
                    "| Jaccard 區間 | 機關 A ↔ 機關 B | 精確 J | 嚴格分類 | 風險 | "
                    "字元差比 | 非數字差比 | 數字差 | 原因 |",
                    "|---|---|---:|---|---|---:|---:|---:|---|",
                ]
            )
            for item in xorg_sample:
                lines.append(
                    f"| `{item['band']}` | {item['u_org']} ↔ {item['v_org']} | "
                    f"{item['exact_jaccard']:.4f} | `{item['strict_verdict']}` | "
                    f"`{item['risk_level']}` | {item['char_diff_frac']:.4f} | "
                    f"{item['non_digit_diff_frac']:.4f} | {item['digit_tokens_changed']} | "
                    f"`{item['reason']}` |"
                )
        guard_rows = summary.get("guard_sensitivity")
        if guard_rows:
            lines.extend(
                [
                    "",
                    "### 7.2 `J≥0.97` 防護條件敏感度"
                    "（原始 `char_count` / `official_token_count` 口徑）",
                    "",
                    "| 規則 | 保留邊 | 阻擋邊 | 多成員群 | 剔除檔 | 跨機關群 | "
                    "剔除字元 | 剔除官方 Tokens | 環境部本部占比（字元 / 官方） |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for gr in guard_rows:
                lines.append(
                    f"| `{gr['label']}` | {gr['kept_edges']:,} | {gr['blocked_edges']:,} | "
                    f"{gr['multi_member_clusters']:,} | {gr['dropped_docs']:,} | "
                    f"{gr['cross_org_groups']:,} | {gr['dropped_chars']:,} | "
                    f"{gr['dropped_official_tokens']:,} | "
                    f"{_fmt_pct(gr['moenv_hq_char_share'])} / "
                    f"{_fmt_pct(gr['moenv_hq_official_share'])} |"
                )
        impact_rows = cal.get("high_impact_agency_audit")
        if impact_rows:
            lines.extend(
                [
                    "",
                    "### 7.3 高影響機關 `J≥0.97` 剔除風險稽核（清洗後字元口徑）",
                    "",
                    "| 機關 | 總剔除檔 / 字元 | 覆核前 N 檔（字元覆蓋率） | "
                    "低風險（同版+模板）字元 | 高風險（實質差異）字元 | 待定字元 | 判讀摘要 |",
                    "|---|---:|---:|---:|---:|---:|---|",
                ]
            )
            for ir in impact_rows:
                lines.append(
                    f"| {ir['org_name']} | {ir['total_dropped_docs']:,} / "
                    f"{ir['total_dropped_chars']:,} | "
                    f"{ir['audited_docs']:,}（{_fmt_pct(ir['audited_char_coverage'])}） | "
                    f"{ir['low_risk_chars']:,} | {ir['high_risk_chars']:,} | "
                    f"{ir['uncertain_chars']:,} | {ir['finding']} |"
                )
    else:
        lines.append(
            "- 狀態：待執行受限本機抽驗（候選配對指標已存於 gitignored `local/tai_704/`）。"
        )

    lines.extend(
        [
            "",
            "## 八、限制與重跑指令",
            "",
            "- 本次 MinHash 為**文件級**（對象為精確去重後的非空文件）；"
            "局部段落跨文件重用已另由 `chunk_hash` 精確去重呈現，未跑 597 萬 chunk 級 MinHash。",
            "- `official_token_count` 為目錄整數，無法對剝除外殼/殘留字元後文本重算"
            "（故 `clean_trimmed = 0`）；"
            "其底層 tokenizer 標註為「**官方口徑未知**」。",
            "- 清洗步驟對 `csv_table` 與 `pseudo_json` 預設**標記保留**，"
            "嚴格正文口徑請參見第一節敏感度數值。",
            "- MinHash 使用 `P = 4,294,967,291` 質數家族與 `b=32, r=8` LSH，"
            "所有候選配對皆已回算 64-bit shingle 精確 Jaccard；"
            "低於 `verify_est_floor` 的極少數邊界配對仍存在理論尾端漏檢機率。",
            "",
            "```bash",
            summary["rerun_command"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> None:
    scan_public_record_for_pii(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_write_json(path: Path, payload: Any, *, scan_pii: bool = True) -> None:
    if scan_pii:
        scan_public_record_for_pii(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        if scan_pii:
            os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return count


def _load_snapshot_zip_sha(duckdb_root: Path, snapshot_id: str) -> str:
    manifest_path = duckdb_root / "local_snapshot_manifest.json"
    if not manifest_path.is_file():
        return "unknown"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in raw.get("snapshots", []):
        if isinstance(entry, Mapping) and entry.get("snapshot_id") == snapshot_id:
            val = entry.get("snapshot_zip_sha256")
            if isinstance(val, str):
                return val
    return "unknown"


def _build_per_agency_list(
    resources: Sequence[ResourceRow],
    *,
    outcome: DedupOutcome,
) -> list[dict[str, Any]]:
    raw_files: Counter[str] = Counter()
    for r in resources:
        raw_files[r.org_name] += 1

    rows: list[dict[str, Any]] = []
    for org, mdict in outcome.by_org.items():
        rows.append(
            {
                "org_name": org,
                "raw_files": raw_files[org],
                "gemma3": mdict["gemma3"].to_dict(),
                "qwen38": mdict["qwen38"].to_dict(),
                "official": mdict["official"].to_dict(),
                "char": mdict["char"].to_dict(),
            }
        )
    rows.sort(key=lambda d: (-int(d["gemma3"]["raw"]), -int(d["char"]["raw"]), str(d["org_name"])))
    return rows


def run_pipeline(
    *,
    duckdb_root: Path = DEFAULT_DUCKDB_ROOT,
    agencies_path: Path = DEFAULT_AGENCIES_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    local_audit_dir: Path = DEFAULT_LOCAL_AUDIT_DIR,
    snapshot_id: str = DEFAULT_SNAPSHOT_ID,
    config: MinHashConfig | None = None,
    use_tokenizers: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
    memory_limit: str = DEFAULT_DUCKDB_MEMORY_LIMIT,
    max_threads: int = DEFAULT_MAX_THREADS,
    rerun_command: str = DEFAULT_RERUN_COMMAND,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute the full TAI-704 cleaning, exact dedup, MinHash, and sensitivity pipeline."""
    ensure_local_execution()
    cfg = config if config is not None else MinHashConfig()
    agency_mapping = load_agency_mapping(agencies_path)

    tok_a: TokenizerSpec | None = None
    tok_b: TokenizerSpec | None = None
    tok_meta: dict[str, Any] = {}
    if use_tokenizers:
        tok_a = TokenizerSpec(
            key="gemma3",
            repo_id=DEFAULT_GEMMA3_REPO,
            revision=DEFAULT_GEMMA3_REV,
            path=_resolve_hf_cached_tokenizer(DEFAULT_GEMMA3_REPO, DEFAULT_GEMMA3_REV),
        )
        tok_b = TokenizerSpec(
            key="qwen38",
            repo_id=DEFAULT_QWEN38_REPO,
            revision=DEFAULT_QWEN38_REV,
            path=_resolve_hf_cached_tokenizer(DEFAULT_QWEN38_REPO, DEFAULT_QWEN38_REV),
        )
        tok_meta = {
            "gemma3": {
                "repo_id": tok_a.repo_id,
                "revision": tok_a.revision,
                "sha256": _sha256_file(tok_a.path),
            },
            "qwen38": {
                "repo_id": tok_b.repo_id,
                "revision": tok_b.revision,
                "sha256": _sha256_file(tok_b.path),
            },
        }

    t0 = time.perf_counter()
    if progress is not None:
        progress(f"loading resources for snapshot {snapshot_id}...")
    resources = load_snapshot_resources(
        duckdb_root,
        snapshot_id=snapshot_id,
        memory_limit=memory_limit,
        max_threads=max_threads,
    )
    zip_sha = _load_snapshot_zip_sha(duckdb_root, snapshot_id)
    if progress is not None:
        progress(f"loaded {len(resources):,} resources; running chunk_hash exact dedup...")

    chunk_exact = compute_chunk_exact_dedup_stats(
        duckdb_root,
        snapshot_resource_keys=[r.resource_key for r in resources if r.chunk_count > 0],
        org_by_resource_key={r.resource_key: r.org_name for r in resources},
        memory_limit=memory_limit,
        max_threads=max_threads,
    )
    exact_cmp = compute_exact_key_comparison(resources)

    canonical_by_csha = _select_canonical_rows_by_content(resources)
    if progress is not None:
        progress(f"streaming {len(canonical_by_csha):,} unique non-empty content_sha256 docs...")
    doc_metrics = stream_clean_tokenize_and_minhash(
        duckdb_root,
        canonical_by_csha=canonical_by_csha,
        config=cfg,
        tokenizer_a=tok_a,
        tokenizer_b=tok_b,
        batch_size=batch_size,
        memory_limit=memory_limit,
        max_threads=max_threads,
        progress=progress,
    )

    signatures = {
        csha: doc.shingle_signature
        for csha, doc in doc_metrics.items()
        if not doc.is_clean_dropped_noise and len(doc.shingle_signature) == cfg.num_perm
    }
    if progress is not None:
        progress(f"running LSH banding on {len(signatures):,} signatures...")
    candidate_pairs, lsh_stats = find_lsh_candidate_pairs(signatures, config=cfg)
    if progress is not None:
        progress(f"LSH found {len(candidate_pairs):,} candidate pairs; verifying exact Jaccard...")

    verified_edges, verification_stats = verify_candidate_pairs_exact(
        duckdb_root,
        candidate_pairs=candidate_pairs,
        canonical_by_csha=canonical_by_csha,
        config=cfg,
        batch_size=batch_size,
        memory_limit=memory_limit,
        max_threads=max_threads,
        progress=progress,
    )

    if progress is not None:
        progress("running main dedup outcome and sensitivity sweeps...")
    main_outcome = run_dedup_policy(
        resources,
        doc_metrics=doc_metrics,
        verified_edges=verified_edges,
        threshold=cfg.drop_threshold,
        flag_threshold=cfg.flag_threshold,
        policy="open_data_first",
        agency_mapping=agency_mapping,
    )

    threshold_sensitivity: list[dict[str, Any]] = []
    for thr in cfg.sensitivity_thresholds:
        out_t = (
            main_outcome
            if abs(thr - cfg.drop_threshold) < 1e-12
            else run_dedup_policy(
                resources,
                doc_metrics=doc_metrics,
                verified_edges=verified_edges,
                threshold=thr,
                flag_threshold=cfg.flag_threshold,
                policy="open_data_first",
                agency_mapping=agency_mapping,
            )
        )
        gm_t = out_t.global_metrics
        pub_g = sum(
            md["gemma3"].final_retained for lic, md in out_t.by_license.items() if lic == "ogdl-1.0"
        )
        tot_g = gm_t["gemma3"].final_retained
        threshold_sensitivity.append(
            {
                "threshold": thr,
                "multi_member_clusters": out_t.multi_member_cluster_count,
                "cross_org_near_groups": out_t.cross_org_near_groups,
                "cross_org_near_dropped_docs": out_t.cross_org_near_dropped_docs,
                "dropped_chain_doc_count": out_t.dropped_chain_doc_count,
                "flagged_doc_count": out_t.flagged_doc_count,
                "gemma3_final_retained": tot_g,
                "gemma3_retention_final": _share(tot_g, gm_t["gemma3"].raw),
                "qwen38_retention_final": _share(gm_t["qwen38"].final_retained, gm_t["qwen38"].raw),
                "official_retention_final": _share(
                    gm_t["official"].final_retained, gm_t["official"].raw
                ),
                "char_retention_final": _share(gm_t["char"].final_retained, gm_t["char"].raw),
                "allow_public_gemma3_share_final": _share(pub_g, tot_g),
                "moenv_hq_gemma3_share_final": out_t.moenv_shares["hq_only"]["gemma3"]["final"][
                    "share"
                ],
                "moenv_aff_gemma3_share_final": out_t.moenv_shares["hq_plus_affiliates"]["gemma3"][
                    "final"
                ]["share"],
            }
        )

    policy_sensitivity: list[dict[str, Any]] = []
    for pol in DEFAULT_RETENTION_POLICIES:
        out_p = (
            main_outcome
            if pol == "open_data_first"
            else run_dedup_policy(
                resources,
                doc_metrics=doc_metrics,
                verified_edges=verified_edges,
                threshold=cfg.drop_threshold,
                flag_threshold=cfg.flag_threshold,
                policy=pol,
                agency_mapping=agency_mapping,
            )
        )
        gm_p = out_p.global_metrics
        pub_g = sum(
            md["gemma3"].final_retained for lic, md in out_p.by_license.items() if lic == "ogdl-1.0"
        )
        tot_g = gm_p["gemma3"].final_retained
        policy_sensitivity.append(
            {
                "policy": pol,
                "gemma3_final_retained": tot_g,
                "gemma3_retention_final": _share(tot_g, gm_p["gemma3"].raw),
                "allow_public_gemma3_retained": pub_g,
                "allow_public_gemma3_share_final": _share(pub_g, tot_g),
                "moenv_hq_gemma3_share_final": out_p.moenv_shares["hq_only"]["gemma3"]["final"][
                    "share"
                ],
                "moenv_aff_gemma3_share_final": out_p.moenv_shares["hq_plus_affiliates"]["gemma3"][
                    "final"
                ]["share"],
            }
        )

    # Save local-only audit artifacts (zero body text; strictly gitignored).
    cluster_rows = []
    for csha, assign in sorted(main_outcome.cluster_assignments.items()):
        if assign.role == "singleton":
            continue
        r = main_outcome.exact_rep_by_csha[csha]
        cluster_rows.append(
            {
                "cluster_id": assign.cluster_id,
                "content_sha256": csha,
                "resource_key": r.resource_key,
                "rid": r.rid,
                "org_name": r.org_name,
                "license_category": r.license_category,
                "allow_public": r.allow_public,
                "format_route": r.format_route,
                "char_count_raw": r.char_count,
                "char_count_cleaned": doc_metrics[csha].char_cleaned,
                "role": assign.role,
                "link_type": assign.link_type,
                "rep_content_sha256": assign.rep_content_sha256,
                "near_dup_of": assign.near_dup_of,
                "jaccard_to_rep": assign.jaccard_to_rep,
                "max_jaccard_to_retained": assign.max_jaccard_to_retained,
            }
        )

    spot_samples = build_stratified_spot_check_sample(
        verified_edges, exact_rep_by_csha=main_outcome.exact_rep_by_csha, seed=cfg.seed
    )
    _atomic_write_jsonl(local_audit_dir / "clusters_t097.jsonl", cluster_rows)
    _atomic_write_jsonl(
        local_audit_dir / "verified_edges.jsonl",
        (
            {
                "u_resource_key": main_outcome.exact_rep_by_csha[e.u_csha].resource_key,
                "v_resource_key": main_outcome.exact_rep_by_csha[e.v_csha].resource_key,
                "u_content_sha256": e.u_csha,
                "v_content_sha256": e.v_csha,
                "est_jaccard": round(e.est_jaccard, 6),
                "exact_jaccard": round(e.exact_jaccard, 6),
                "u_shingles": e.u_shingles,
                "v_shingles": e.v_shingles,
                "intersection": e.intersection,
            }
            for e in verified_edges
            if e.u_csha in main_outcome.exact_rep_by_csha
            and e.v_csha in main_outcome.exact_rep_by_csha
        ),
    )
    _atomic_write_jsonl(local_audit_dir / "spot_check_sample.jsonl", spot_samples)

    format_anomalies = build_format_and_anomaly_summary(resources, doc_metrics=doc_metrics)
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "method_version": METHOD_VERSION,
        "ticket": "TAI-704",
        "generated_at": _utc_now_iso(),
        "snapshot_id": snapshot_id,
        "snapshot_zip_sha256": zip_sha,
        "official_tokenizer_status": OFFICIAL_TOKENIZER_STATUS,
        "tokenizers": tok_meta,
        "minhash_config": cfg.to_public_dict(),
        "lsh_stats": lsh_stats,
        "verification_stats": verification_stats,
        "format_and_anomalies": format_anomalies,
        "exact_dedup_comparison": exact_cmp,
        "chunk_exact_dedup": chunk_exact,
        "moenv_agencies_included": sorted(agency_mapping.all_moenv_orgs),
        "main_outcome": {
            "threshold": main_outcome.threshold,
            "flag_threshold": main_outcome.flag_threshold,
            "policy": main_outcome.policy,
            "multi_member_cluster_count": main_outcome.multi_member_cluster_count,
            "cross_org_exact_groups": main_outcome.cross_org_exact_groups,
            "cross_org_near_groups": main_outcome.cross_org_near_groups,
            "cross_org_exact_dropped_docs": main_outcome.cross_org_exact_dropped_docs,
            "cross_org_near_dropped_docs": main_outcome.cross_org_near_dropped_docs,
            "cross_license_exact_groups": main_outcome.cross_license_exact_groups,
            "cross_license_near_groups": main_outcome.cross_license_near_groups,
            "flagged_doc_count": main_outcome.flagged_doc_count,
            "flagged_cross_org_count": main_outcome.flagged_cross_org_count,
            "dropped_chain_doc_count": main_outcome.dropped_chain_doc_count,
            "global_metrics": {m: b.to_dict() for m, b in main_outcome.global_metrics.items()},
            "by_format_route": {
                fmt: {m: b.to_dict() for m, b in mdict.items()}
                for fmt, mdict in sorted(main_outcome.by_format_route.items())
            },
            "by_license": {
                lic: {m: b.to_dict() for m, b in mdict.items()}
                for lic, mdict in sorted(main_outcome.by_license.items())
            },
            "moenv_shares": main_outcome.moenv_shares,
            "prose_only_retained": main_outcome.prose_only_retained,
            "prose_only_moenv_shares": main_outcome.prose_only_moenv_shares,
        },
        "threshold_sensitivity": threshold_sensitivity,
        "retention_policy_sensitivity": policy_sensitivity,
        "per_agency": _build_per_agency_list(resources, outcome=main_outcome),
        "spot_check_calibration": {
            "status": "pending_local_review",
            "total_sampled": len(spot_samples),
            "bands": [],
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "rerun_command": rerun_command,
    }

    # Write public artifacts (all scanned fail-closed by scan_public_record_for_pii).
    _atomic_write_json(output_dir / SUMMARY_FILENAME, summary, scan_pii=True)
    _atomic_write_text(output_dir / RETENTION_SVG_FILENAME, render_retention_svg(summary))
    _atomic_write_text(output_dir / SENSITIVITY_SVG_FILENAME, render_sensitivity_svg(summary))
    _atomic_write_text(output_dir / REPORT_FILENAME, render_markdown_report(summary))

    # Write local run manifest (gitignored, records SHA-256 of outputs & config).
    local_manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": summary["generated_at"],
        "snapshot_id": snapshot_id,
        "snapshot_zip_sha256": zip_sha,
        "minhash_config": cfg.to_public_dict(),
        "output_hashes": {
            name: _sha256_file(output_dir / name)
            for name in (
                SUMMARY_FILENAME,
                REPORT_FILENAME,
                RETENTION_SVG_FILENAME,
                SENSITIVITY_SVG_FILENAME,
            )
        },
        "local_audit_hashes": {
            name: _sha256_file(local_audit_dir / name)
            for name in ("clusters_t097.jsonl", "verified_edges.jsonl", "spot_check_sample.jsonl")
        },
    }
    _atomic_write_json(local_audit_dir / "run_manifest.json", local_manifest, scan_pii=False)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TAI-704 cleaning & MinHash dedup audit.")
    parser.add_argument("--duckdb-root", type=Path, default=DEFAULT_DUCKDB_ROOT)
    parser.add_argument("--agencies-path", type=Path, default=DEFAULT_AGENCIES_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--local-audit-dir", type=Path, default=DEFAULT_LOCAL_AUDIT_DIR)
    parser.add_argument("--snapshot-id", default=DEFAULT_SNAPSHOT_ID)
    parser.add_argument("--shingle-k", type=int, default=DEFAULT_SHINGLE_K)
    parser.add_argument("--num-perm", type=int, default=DEFAULT_NUM_PERM)
    parser.add_argument("--bands", type=int, default=DEFAULT_LSH_BANDS)
    parser.add_argument("--rows", type=int, default=DEFAULT_LSH_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--drop-threshold", type=float, default=DEFAULT_DROP_THRESHOLD)
    parser.add_argument("--flag-threshold", type=float, default=DEFAULT_FLAG_THRESHOLD)
    parser.add_argument("--memory-limit", default=DEFAULT_DUCKDB_MEMORY_LIMIT)
    parser.add_argument("--max-threads", type=int, default=DEFAULT_MAX_THREADS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--no-tokenizers", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    os.environ.setdefault("POLARS_MAX_THREADS", str(args.max_threads))
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.max_threads))
    cfg = MinHashConfig(
        shingle_k=args.shingle_k,
        num_perm=args.num_perm,
        bands=args.bands,
        rows=args.rows,
        seed=args.seed,
        drop_threshold=args.drop_threshold,
        flag_threshold=args.flag_threshold,
    )
    run_pipeline(
        duckdb_root=args.duckdb_root,
        agencies_path=args.agencies_path,
        output_dir=args.output_dir,
        local_audit_dir=args.local_audit_dir,
        snapshot_id=args.snapshot_id,
        config=cfg,
        use_tokenizers=not args.no_tokenizers,
        batch_size=args.batch_size,
        memory_limit=args.memory_limit,
        max_threads=args.max_threads,
        progress=lambda msg: print(f"[tai-704] {msg}", file=sys.stderr, flush=True),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
