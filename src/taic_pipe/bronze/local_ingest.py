"""Local-only streaming TAIC snapshot ingester and DuckDB/Parquet builder (TAI-691).

Streams ``taic-YYYYMMDD.zip`` archives from local storage (default
``/Volumes/WD18T/taic``) without extracting them, joins members against the
sanitized TAI-689 catalog using ``resource_key = rid[6:]``, writes Zstd-compressed
``resources.parquet`` and ``chunks.parquet`` tables plus a DuckDB view entry
point on the internal SSD, and emits a zero-content ``local_snapshot_manifest.json``
compatible with ``taic_pipe.bronze.catalog.compute_local_lag()``.

Security & governance invariants:
- Fail-closed rejection when ``GITHUB_ACTIONS=true``.
- Corpus text is written only to local SSD Parquet files (never logged, never
  placed in ``local_snapshot_manifest.json`` or ``ingest_report.json``).
- Both ``local_snapshot_manifest.json`` and ``ingest_report.json`` pass
  ``scan_public_record_for_pii()`` before atomic write.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Final

import duckdb
import ijson  # type: ignore[import-untyped]
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from taic_pipe.bronze.catalog import coerce_optional_int, extract_resource_key
from taic_pipe.pii import scan_public_record_for_pii

DEFAULT_ARCHIVE_ROOT: Final[Path] = Path("/Volumes/WD18T/taic")
DEFAULT_CATALOG_DIR: Final[Path] = Path("data/bronze/catalog")
DEFAULT_LOCAL_DB_ROOT: Final[Path] = Path("local/taic_duckdb")
LOCAL_DB_ROOT_ENV: Final[str] = "TAIC_LOCAL_DB_ROOT"

LARGE_FILE_THRESHOLD_BYTES: Final[int] = 512 * 1024 * 1024
DEFAULT_MIN_CHUNK_CHARS: Final[int] = 600
DEFAULT_MAX_CHUNK_CHARS: Final[int] = 1200
DEFAULT_CHUNK_BATCH_ROWS: Final[int] = 50_000
DEFAULT_CHUNK_BATCH_CHARS: Final[int] = 32 * 1024 * 1024
_READ_CHUNK_BYTES: Final[int] = 1024 * 1024
_ZIP_HASH_CHUNK_BYTES: Final[int] = 8 * 1024 * 1024
SCHEMA_VERSION: Final[int] = 1

_SNAPSHOT_ZIP_RE: Final = re.compile(r"^taic-(\d{8})\.zip$")
_BLANK_LINE_RE: Final = re.compile(r"\n[ \t]*\n+")
_OCR_WRAPPED_RE: Final = re.compile(r"^\{\s*['\"]?text['\"]?\s*:")
_PSEUDO_JSON_RE: Final = re.compile(
    r"^(?:\[\s*\{|\{\s*['\"][^'\"]+['\"]\s*:|\{\s*[A-Za-z_]\w*\s*:)"
)
_SENTENCE_BREAK_CHARS: Final[frozenset[str]] = frozenset("。！？!?；;")

_UNSET: Final[object] = object()
_NON_STRING: Final[object] = object()

RESOURCES_SCHEMA: Final = pa.schema(
    [
        ("rid", pa.string()),
        ("resource_key", pa.string()),
        ("file_sha256", pa.string()),
        ("content_sha256", pa.string()),
        ("file_size_bytes", pa.int64()),
        ("snapshot_ids", pa.list_(pa.string())),
        ("first_snapshot_id", pa.string()),
        ("last_snapshot_id", pa.string()),
        ("snapshot_count", pa.int32()),
        ("is_latest_version", pa.bool_()),
        ("in_catalog", pa.bool_()),
        ("pid", pa.string()),
        ("org_name", pa.string()),
        ("license_category", pa.string()),
        ("allow_public", pa.bool_()),
        ("char_count", pa.int64()),
        ("chunk_count", pa.int32()),
        ("official_token_count", pa.int64()),
        ("hash", pa.string()),
        ("format_route", pa.string()),
        ("parse_status", pa.string()),
        ("error_reason", pa.string()),
        ("parser_mode", pa.string()),
        ("source_zip", pa.string()),
    ]
)

CHUNKS_SCHEMA: Final = pa.schema(
    [
        ("rid", pa.string()),
        ("resource_key", pa.string()),
        ("file_sha256", pa.string()),
        ("chunk_index", pa.int32()),
        ("text", pa.string()),
        ("char_count", pa.int32()),
        ("chunk_hash", pa.string()),
    ]
)


class LocalIngestError(RuntimeError):
    """Base error raised by the local snapshot ingester."""


class LocalOnlyError(LocalIngestError):
    """Raised when local-only ingestion is attempted inside GitHub Actions."""


@dataclass(frozen=True)
class _CatalogEntry:
    rid: str
    pid: str | None
    org_name: str | None
    license_category: str | None
    allow_public: bool | None
    official_token_count: int | None
    catalog_hash: str | None


@dataclass
class _ResourceVersion:
    rid: str | None
    resource_key: str
    file_sha256: str
    content_sha256: str | None
    file_size_bytes: int
    snapshot_ids: list[str]
    first_snapshot_id: str
    last_snapshot_id: str
    last_snapshot_order: int
    in_catalog: bool
    pid: str | None
    org_name: str | None
    license_category: str | None
    allow_public: bool | None
    char_count: int
    chunk_count: int
    official_token_count: int | None
    catalog_hash: str | None
    format_route: str
    parse_status: str
    error_reason: str | None
    parser_mode: str
    source_zip: str


@dataclass
class _SnapshotRecord:
    snapshot_id: str
    archive_filename: str
    snapshot_zip_sha256: str
    sha256sums_verified: bool | None
    file_count: int = 0
    uncompressed_bytes: int = 0
    matched_catalog_count: int = 0
    unmatched_catalog_count: int = 0
    parse_ok_count: int = 0
    parse_error_count: int = 0
    parser_json_loads_count: int = 0
    parser_ijson_stream_count: int = 0
    error_reasons: Counter[str] = field(default_factory=Counter)
    member_hashes: dict[str, str] = field(default_factory=dict)
    member_content_hashes: dict[str, str | None] = field(default_factory=dict)
    member_sizes: dict[str, int] = field(default_factory=dict)
    member_parse_status: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _ParsedMember:
    file_sha256: str
    file_size_bytes: int
    parser_mode: str
    parse_status: str
    error_reason: str | None
    content: str | None
    has_formfeeds: bool


class _HashingReader(io.RawIOBase):
    """Wraps a binary zip member stream to compute SHA-256 while streaming."""

    def __init__(self, stream: io.BufferedReader | Any) -> None:
        self._stream = stream
        self._hasher = hashlib.sha256()
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        chunk: bytes = self._stream.read(size)
        if chunk:
            self._hasher.update(chunk)
            self.bytes_read += len(chunk)
        return chunk

    def readinto(self, b: Any) -> int:
        chunk = self.read(len(b))
        n = len(chunk)
        b[:n] = chunk
        return n

    def drain(self) -> None:
        while True:
            chunk = self.read(_READ_CHUNK_BYTES)
            if not chunk:
                break

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


class _ChunkWriter:
    """Streaming Zstd Parquet writer that keeps peak RAM bounded."""

    def __init__(
        self,
        path: Path,
        *,
        batch_rows: int = DEFAULT_CHUNK_BATCH_ROWS,
        batch_chars: int = DEFAULT_CHUNK_BATCH_CHARS,
    ) -> None:
        self._path = path
        self._batch_rows = batch_rows
        self._batch_chars = batch_chars
        self._writer = pq.ParquetWriter(
            str(path),
            CHUNKS_SCHEMA,
            compression="zstd",
            compression_level=3,
        )
        self._rids: list[str | None] = []
        self._keys: list[str] = []
        self._file_hashes: list[str] = []
        self._indices: list[int] = []
        self._texts: list[str] = []
        self._char_counts: list[int] = []
        self._chunk_hashes: list[str] = []
        self._pending_chars = 0
        self.total_rows = 0

    def append_file_chunks(
        self,
        *,
        rid: str | None,
        resource_key: str,
        file_sha256: str,
        chunks: list[str],
    ) -> None:
        for idx, text in enumerate(chunks):
            chunk_len = len(text)
            chunk_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            self._rids.append(rid)
            self._keys.append(resource_key)
            self._file_hashes.append(file_sha256)
            self._indices.append(idx)
            self._texts.append(text)
            self._char_counts.append(chunk_len)
            self._chunk_hashes.append(chunk_hash)
            self._pending_chars += chunk_len
            self.total_rows += 1
            if len(self._texts) >= self._batch_rows or self._pending_chars >= self._batch_chars:
                self.flush()

    def flush(self) -> None:
        if not self._texts:
            return
        table = pa.table(
            {
                "rid": pa.array(self._rids, type=pa.string()),
                "resource_key": pa.array(self._keys, type=pa.string()),
                "file_sha256": pa.array(self._file_hashes, type=pa.string()),
                "chunk_index": pa.array(self._indices, type=pa.int32()),
                "text": pa.array(self._texts, type=pa.string()),
                "char_count": pa.array(self._char_counts, type=pa.int32()),
                "chunk_hash": pa.array(self._chunk_hashes, type=pa.string()),
            },
            schema=CHUNKS_SCHEMA,
        )
        self._writer.write_table(table)
        self._rids.clear()
        self._keys.clear()
        self._file_hashes.clear()
        self._indices.clear()
        self._texts.clear()
        self._char_counts.clear()
        self._chunk_hashes.clear()
        self._pending_chars = 0

    def close(self) -> None:
        self.flush()
        self._writer.close()


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def ensure_local_execution(env: Mapping[str, str] | None = None) -> None:
    """Fail closed when executed inside GitHub Actions."""
    source_env = os.environ if env is None else env
    if source_env.get("GITHUB_ACTIONS", "").strip().lower() == "true":
        raise LocalOnlyError(
            "Local snapshot ingestion is forbidden in GitHub Actions "
            "(GITHUB_ACTIONS=true detected)."
        )


def resolve_output_dir(output_dir: Path | None, env: Mapping[str, str] | None = None) -> Path:
    """Resolve the local SSD output directory from argument, env var, or default."""
    if output_dir is not None:
        return output_dir.expanduser().resolve()
    source_env = os.environ if env is None else env
    env_root = source_env.get(LOCAL_DB_ROOT_ENV, "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return DEFAULT_LOCAL_DB_ROOT.resolve()


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_ZIP_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_sha256sums(archive_root: Path) -> dict[str, str]:
    sums_path = archive_root / "SHA256SUMS"
    if not sums_path.exists():
        return {}
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) != 2:
            raise LocalIngestError(f"Malformed line in SHA256SUMS: {stripped!r}")
        digest = parts[0].strip().lower()
        name = parts[1].strip().lstrip("*").strip()
        if name:
            expected[PurePosixPath(name).name] = digest
    return expected


def discover_snapshot_zips(archive_root: Path) -> list[tuple[str, Path]]:
    """Discover ``taic-YYYYMMDD.zip`` archives sorted chronologically."""
    if not archive_root.exists():
        raise LocalIngestError(f"Archive root does not exist: {archive_root}")
    found: list[tuple[str, Path]] = []
    for entry in sorted(archive_root.iterdir()):
        if not entry.is_file():
            continue
        match = _SNAPSHOT_ZIP_RE.match(entry.name)
        if match:
            found.append((match.group(1), entry))
    if not found:
        raise LocalIngestError(f"No taic-YYYYMMDD.zip archives found in {archive_root}")
    found.sort(key=lambda pair: pair[0])
    return found


def _load_catalog_index(catalog_dir: Path) -> tuple[dict[str, _CatalogEntry], int]:
    resources_path = catalog_dir / "resources.json"
    datasets_path = catalog_dir / "datasets.json"
    if not resources_path.exists():
        raise LocalIngestError(f"Catalog resources.json not found: {resources_path}")

    datasets_by_pid: dict[str, Mapping[str, Any]] = {}
    if datasets_path.exists():
        raw_datasets = json.loads(datasets_path.read_text(encoding="utf-8"))
        if not isinstance(raw_datasets, list):
            raise LocalIngestError("Catalog datasets.json must be a JSON list")
        for ds in raw_datasets:
            if isinstance(ds, Mapping) and isinstance(ds.get("pid"), str):
                datasets_by_pid[ds["pid"]] = ds

    raw_resources = json.loads(resources_path.read_text(encoding="utf-8"))
    if not isinstance(raw_resources, list):
        raise LocalIngestError("Catalog resources.json must be a JSON list")

    index: dict[str, _CatalogEntry] = {}
    for res in raw_resources:
        if not isinstance(res, Mapping):
            continue
        rid = res.get("rid")
        if not isinstance(rid, str) or not rid.strip():
            continue
        rid_clean = rid.strip()
        key_raw = res.get("resource_key")
        key = key_raw.strip() if isinstance(key_raw, str) and key_raw.strip() else None
        if key is None:
            key = extract_resource_key(rid_clean)
        if key is None:
            continue

        pid_raw = res.get("pid")
        pid = pid_raw.strip() if isinstance(pid_raw, str) and pid_raw.strip() else None
        ds = datasets_by_pid.get(pid) if pid is not None else None

        org_raw = ds.get("org_name") if ds is not None else None
        org_name = org_raw.strip() if isinstance(org_raw, str) and org_raw.strip() else None

        lic_raw = res.get("license_category")
        if not isinstance(lic_raw, str) and ds is not None:
            lic_raw = ds.get("license_category")
        license_category = lic_raw.strip() if isinstance(lic_raw, str) and lic_raw.strip() else None

        allow_raw = res.get("allow_public")
        if not isinstance(allow_raw, bool) and ds is not None:
            allow_raw = ds.get("allow_public")
        allow_public = allow_raw if isinstance(allow_raw, bool) else None

        hash_raw = res.get("hash")
        catalog_hash = (
            hash_raw.strip().lower() if isinstance(hash_raw, str) and hash_raw.strip() else None
        )

        index[key] = _CatalogEntry(
            rid=rid_clean,
            pid=pid,
            org_name=org_name,
            license_category=license_category,
            allow_public=allow_public,
            official_token_count=coerce_optional_int(res.get("official_token_count")),
            catalog_hash=catalog_hash,
        )
    return index, len(index)


def _hash_zip_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> tuple[str, int]:
    hasher = hashlib.sha256()
    size = 0
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def _parse_member_json_bytes(raw_bytes: bytes, file_sha256: str) -> _ParsedMember:
    file_size = len(raw_bytes)
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="json_loads",
            parse_status="error",
            error_reason="invalid_utf8",
            content=None,
            has_formfeeds=False,
        )
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="json_loads",
            parse_status="error",
            error_reason="invalid_json",
            content=None,
            has_formfeeds=False,
        )
    if not isinstance(decoded, Mapping):
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="json_loads",
            parse_status="error",
            error_reason="invalid_root_type",
            content=None,
            has_formfeeds=False,
        )
    if "content" not in decoded:
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="json_loads",
            parse_status="error",
            error_reason="missing_content",
            content=None,
            has_formfeeds=False,
        )
    content = decoded["content"]
    if content is None:
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="json_loads",
            parse_status="error",
            error_reason="null_content",
            content=None,
            has_formfeeds=False,
        )
    if not isinstance(content, str):
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="json_loads",
            parse_status="error",
            error_reason="non_string_content",
            content=None,
            has_formfeeds=False,
        )
    return _ParsedMember(
        file_sha256=file_sha256,
        file_size_bytes=file_size,
        parser_mode="json_loads",
        parse_status="ok",
        error_reason=None,
        content=content,
        has_formfeeds="\f" in content,
    )


def _parse_member_ijson(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> _ParsedMember:
    error_reason: str | None = None
    saw_root = False
    saw_content = False
    content_value: Any = _UNSET

    with zf.open(info, "r") as raw_stream:
        reader = _HashingReader(raw_stream)
        try:
            for prefix, event, value in ijson.parse(reader, buf_size=_READ_CHUNK_BYTES):
                if not saw_root:
                    saw_root = True
                    if event != "start_map":
                        error_reason = "invalid_root_type"
                        break
                if prefix == "content":
                    if event == "string":
                        saw_content = True
                        content_value = value
                    elif event == "null":
                        saw_content = True
                        content_value = None
                    elif event in ("boolean", "number", "start_map", "start_array"):
                        saw_content = True
                        content_value = _NON_STRING
        except UnicodeDecodeError:
            error_reason = "invalid_utf8"
        except (ijson.JSONError, ValueError):
            error_reason = "invalid_json"
        finally:
            reader.drain()

    file_sha256 = reader.hexdigest()
    file_size = reader.bytes_read

    if error_reason is not None:
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="ijson_stream",
            parse_status="error",
            error_reason=error_reason,
            content=None,
            has_formfeeds=False,
        )
    if not saw_root:
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="ijson_stream",
            parse_status="error",
            error_reason="invalid_json",
            content=None,
            has_formfeeds=False,
        )
    if not saw_content:
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="ijson_stream",
            parse_status="error",
            error_reason="missing_content",
            content=None,
            has_formfeeds=False,
        )
    if content_value is None:
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="ijson_stream",
            parse_status="error",
            error_reason="null_content",
            content=None,
            has_formfeeds=False,
        )
    if content_value is _NON_STRING or not isinstance(content_value, str):
        return _ParsedMember(
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            parser_mode="ijson_stream",
            parse_status="error",
            error_reason="non_string_content",
            content=None,
            has_formfeeds=False,
        )
    return _ParsedMember(
        file_sha256=file_sha256,
        file_size_bytes=file_size,
        parser_mode="ijson_stream",
        parse_status="ok",
        error_reason=None,
        content=content_value,
        has_formfeeds="\f" in content_value,
    )


def _read_and_parse_member(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    streaming_threshold_bytes: int,
) -> _ParsedMember:
    if info.file_size >= streaming_threshold_bytes:
        return _parse_member_ijson(zf, info)

    # Guard against spoofed zip headers where actual uncompressed size exceeds threshold.
    hasher = hashlib.sha256()
    buf = bytearray()
    exceeded = False
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            if len(buf) + len(chunk) >= streaming_threshold_bytes:
                exceeded = True
                break
            hasher.update(chunk)
            buf.extend(chunk)
    if exceeded:
        return _parse_member_ijson(zf, info)
    return _parse_member_json_bytes(bytes(buf), hasher.hexdigest())


def normalize_content_lossless(raw_content: str) -> str:
    """Normalize line endings and formfeeds without mutating characters or scripts."""
    return raw_content.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")


def classify_format_route(normalized_content: str, *, has_formfeeds: bool) -> str:
    """Classify a document into plain_text, ocr_wrapped, pseudo_json, csv_table, or empty."""
    stripped = normalized_content.lstrip()
    if not stripped:
        return "empty"
    prefix = stripped[:300]
    if _OCR_WRAPPED_RE.match(prefix):
        return "ocr_wrapped"
    if _PSEUDO_JSON_RE.match(prefix):
        return "pseudo_json"
    if not has_formfeeds:
        nl_pos = prefix.find("\n")
        first_line = prefix if nl_pos == -1 else prefix[:nl_pos]
        if first_line.count(",") >= 3:
            return "csv_table"
    return "plain_text"


def _split_oversized_segment(segment: str, *, min_chars: int, max_chars: int) -> list[str]:
    pieces: list[str] = []
    length = len(segment)
    cursor = 0
    while cursor < length:
        while cursor < length and segment[cursor].isspace():
            cursor += 1
        if cursor >= length:
            break
        remaining = length - cursor
        if remaining <= max_chars:
            tail = segment[cursor:].strip()
            if tail:
                pieces.append(tail)
            break

        window_start = cursor + min_chars
        window_end = cursor + max_chars
        cut: int | None = None
        for idx in range(window_end - 1, window_start - 1, -1):
            if segment[idx] in _SENTENCE_BREAK_CHARS:
                cut = idx + 1
                break
        if cut is None:
            nl_idx = segment.rfind("\n", window_start, window_end)
            if nl_idx != -1:
                cut = nl_idx + 1
        if cut is None:
            cut = window_end

        piece = segment[cursor:cut].strip()
        if piece:
            pieces.append(piece)
        cursor = cut
    return pieces


def chunk_text(
    normalized_content: str,
    *,
    min_chars: int = DEFAULT_MIN_CHUNK_CHARS,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> list[str]:
    """Deterministically split normalized text into bounded paragraph-aligned chunks."""
    if min_chars < 1 or max_chars < min_chars:
        raise ValueError(f"Invalid chunk bounds: min_chars={min_chars}, max_chars={max_chars}")
    if not normalized_content.strip():
        return []

    raw_paragraphs = _BLANK_LINE_RE.split(normalized_content)
    units: list[str] = []
    for para in raw_paragraphs:
        cleaned = para.strip()
        if not cleaned:
            continue
        if len(cleaned) <= max_chars:
            units.append(cleaned)
        else:
            units.extend(
                _split_oversized_segment(cleaned, min_chars=min_chars, max_chars=max_chars)
            )

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    for unit in units:
        add_len = len(unit) if not current_parts else len(unit) + 2
        if current_parts and current_len + add_len > max_chars:
            chunks.append("\n\n".join(current_parts))
            current_parts = [unit]
            current_len = len(unit)
        else:
            current_parts.append(unit)
            current_len += add_len
    if current_parts:
        chunks.append("\n\n".join(current_parts))
    return chunks


def _atomic_write_json(
    path: Path,
    payload: Any,
    *,
    compact: bool = False,
) -> None:
    scan_public_record_for_pii(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    else:
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _write_resources_parquet(
    path: Path,
    versions: list[_ResourceVersion],
) -> None:
    latest_order_by_key: dict[str, tuple[str, int]] = {}
    for ver in versions:
        marker = (ver.last_snapshot_id, ver.last_snapshot_order)
        prev = latest_order_by_key.get(ver.resource_key)
        if prev is None or marker > prev:
            latest_order_by_key[ver.resource_key] = marker

    ordered = sorted(versions, key=lambda v: (v.resource_key, v.first_snapshot_id, v.file_sha256))
    table = pa.table(
        {
            "rid": pa.array([v.rid for v in ordered], type=pa.string()),
            "resource_key": pa.array([v.resource_key for v in ordered], type=pa.string()),
            "file_sha256": pa.array([v.file_sha256 for v in ordered], type=pa.string()),
            "content_sha256": pa.array([v.content_sha256 for v in ordered], type=pa.string()),
            "file_size_bytes": pa.array([v.file_size_bytes for v in ordered], type=pa.int64()),
            "snapshot_ids": pa.array([v.snapshot_ids for v in ordered], type=pa.list_(pa.string())),
            "first_snapshot_id": pa.array([v.first_snapshot_id for v in ordered], type=pa.string()),
            "last_snapshot_id": pa.array([v.last_snapshot_id for v in ordered], type=pa.string()),
            "snapshot_count": pa.array([len(v.snapshot_ids) for v in ordered], type=pa.int32()),
            "is_latest_version": pa.array(
                [
                    (v.last_snapshot_id, v.last_snapshot_order)
                    == latest_order_by_key[v.resource_key]
                    for v in ordered
                ],
                type=pa.bool_(),
            ),
            "in_catalog": pa.array([v.in_catalog for v in ordered], type=pa.bool_()),
            "pid": pa.array([v.pid for v in ordered], type=pa.string()),
            "org_name": pa.array([v.org_name for v in ordered], type=pa.string()),
            "license_category": pa.array([v.license_category for v in ordered], type=pa.string()),
            "allow_public": pa.array([v.allow_public for v in ordered], type=pa.bool_()),
            "char_count": pa.array([v.char_count for v in ordered], type=pa.int64()),
            "chunk_count": pa.array([v.chunk_count for v in ordered], type=pa.int32()),
            "official_token_count": pa.array(
                [v.official_token_count for v in ordered], type=pa.int64()
            ),
            "hash": pa.array([v.catalog_hash for v in ordered], type=pa.string()),
            "format_route": pa.array([v.format_route for v in ordered], type=pa.string()),
            "parse_status": pa.array([v.parse_status for v in ordered], type=pa.string()),
            "error_reason": pa.array([v.error_reason for v in ordered], type=pa.string()),
            "parser_mode": pa.array([v.parser_mode for v in ordered], type=pa.string()),
            "source_zip": pa.array([v.source_zip for v in ordered], type=pa.string()),
        },
        schema=RESOURCES_SCHEMA,
    )
    pq.write_table(table, str(path), compression="zstd", compression_level=3)


def _write_duckdb_views(
    db_tmp_path: Path,
    *,
    resources_final_path: Path,
    chunks_final_path: Path,
) -> None:
    if db_tmp_path.exists():
        db_tmp_path.unlink()
    res_escaped = str(resources_final_path.resolve()).replace("'", "''")
    chk_escaped = str(chunks_final_path.resolve()).replace("'", "''")
    con = duckdb.connect(str(db_tmp_path))
    try:
        con.execute(
            f"CREATE OR REPLACE VIEW resources AS SELECT * FROM read_parquet('{res_escaped}')"
        )
        con.execute(f"CREATE OR REPLACE VIEW chunks AS SELECT * FROM read_parquet('{chk_escaped}')")
    finally:
        con.close()


def _compute_transitions_and_identicals(
    snapshots: list[_SnapshotRecord],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    transitions: list[dict[str, Any]] = []
    byte_identical_pairs: list[dict[str, Any]] = []
    for prev_snap, curr_snap in zip(snapshots, snapshots[1:], strict=False):
        prev_h = prev_snap.member_hashes
        curr_h = curr_snap.member_hashes
        prev_keys = set(prev_h)
        curr_keys = set(curr_h)
        common = prev_keys & curr_keys
        unchanged = sum(1 for key in common if prev_h[key] == curr_h[key])
        content_changed = len(common) - unchanged
        added_keys = curr_keys - prev_keys
        removed_keys = prev_keys - curr_keys

        added_file_hashes = {curr_h[key] for key in added_keys}
        all_curr_file_hashes = set(curr_h.values())
        superseded_count = sum(1 for key in removed_keys if prev_h[key] in added_file_hashes)
        superseded_anywhere_count = sum(
            1 for key in removed_keys if prev_h[key] in all_curr_file_hashes
        )
        truly_removed_count = len(removed_keys) - superseded_count

        added_content_hashes = {
            curr_snap.member_content_hashes[key]
            for key in added_keys
            if curr_snap.member_content_hashes.get(key) is not None
        }
        superseded_by_content_count = sum(
            1
            for key in removed_keys
            if prev_snap.member_content_hashes.get(key) is not None
            and prev_snap.member_content_hashes[key] in added_content_hashes
        )

        transitions.append(
            {
                "from_snapshot_id": prev_snap.snapshot_id,
                "to_snapshot_id": curr_snap.snapshot_id,
                "from_count": prev_snap.file_count,
                "to_count": curr_snap.file_count,
                "common_count": len(common),
                "unchanged_count": unchanged,
                "content_changed_count": content_changed,
                "added_count": len(added_keys),
                "removed_count": len(removed_keys),
                "superseded_count": superseded_count,
                "superseded_anywhere_in_target_count": superseded_anywhere_count,
                "truly_removed_count": truly_removed_count,
                "superseded_by_content_count": superseded_by_content_count,
            }
        )
        if not added_keys and not removed_keys and content_changed == 0:
            byte_identical_pairs.append(
                {
                    "from_snapshot_id": prev_snap.snapshot_id,
                    "to_snapshot_id": curr_snap.snapshot_id,
                    "member_count": curr_snap.file_count,
                    "same_zip_container_sha256": (
                        prev_snap.snapshot_zip_sha256 == curr_snap.snapshot_zip_sha256
                    ),
                }
            )
    return transitions, byte_identical_pairs


def _build_manifest_payload(
    *,
    generated_at: str,
    snapshots: list[_SnapshotRecord],
) -> dict[str, Any]:
    latest = snapshots[-1]
    files = [
        {
            "snapshot_id": latest.snapshot_id,
            "snapshot_zip_sha256": latest.snapshot_zip_sha256,
            "resource_key": key,
            "file_sha256": latest.member_hashes[key],
            "content_sha256": latest.member_content_hashes.get(key),
            "file_size_bytes": latest.member_sizes[key],
            "parse_status": latest.member_parse_status[key],
        }
        for key in sorted(latest.member_hashes)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "latest_snapshot_id": latest.snapshot_id,
        "hash_algorithm": "sha256",
        "snapshots": [
            {
                "snapshot_id": s.snapshot_id,
                "archive_filename": s.archive_filename,
                "snapshot_zip_sha256": s.snapshot_zip_sha256,
                "file_count": s.file_count,
                "uncompressed_bytes": s.uncompressed_bytes,
            }
            for s in snapshots
        ],
        "files": files,
    }


def ingest_local_snapshots(
    *,
    archive_root: Path = DEFAULT_ARCHIVE_ROOT,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    output_dir: Path | None = None,
    streaming_threshold_bytes: int = LARGE_FILE_THRESHOLD_BYTES,
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    env: Mapping[str, str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Stream all snapshot zips into local SSD Zstd Parquet + DuckDB + zero-content manifest."""
    ensure_local_execution(env)
    if streaming_threshold_bytes < 1:
        raise ValueError(f"streaming_threshold_bytes must be >= 1, got {streaming_threshold_bytes}")

    resolved_out = resolve_output_dir(output_dir, env)
    resolved_archive = archive_root.expanduser().resolve()
    resolved_catalog = catalog_dir.expanduser().resolve()

    snapshot_zips = discover_snapshot_zips(resolved_archive)
    expected_sha256 = _load_sha256sums(resolved_archive)
    catalog_index, catalog_total = _load_catalog_index(resolved_catalog)

    resolved_out.mkdir(parents=True, exist_ok=True)
    resources_final = resolved_out / "resources.parquet"
    chunks_final = resolved_out / "chunks.parquet"
    duckdb_final = resolved_out / "taic_local.duckdb"
    manifest_final = resolved_out / "local_snapshot_manifest.json"
    report_final = resolved_out / "ingest_report.json"

    resources_tmp = resolved_out / ".resources.parquet.tmp"
    chunks_tmp = resolved_out / ".chunks.parquet.tmp"
    duckdb_tmp = resolved_out / ".taic_local.duckdb.tmp"

    versions_by_id: dict[tuple[str, str], _ResourceVersion] = {}
    versions_by_key: dict[str, dict[str, _ResourceVersion]] = {}
    snapshots: list[_SnapshotRecord] = []
    chunk_writer = _ChunkWriter(chunks_tmp)

    def _emit(message: str) -> None:
        if progress is not None:
            progress(message)

    try:
        for order_idx, (snapshot_id, zip_path) in enumerate(snapshot_zips):
            zip_sha256 = _sha256_file(zip_path)
            sha256_expected = expected_sha256.get(zip_path.name)
            verified: bool | None = None
            if sha256_expected is not None:
                if zip_sha256 != sha256_expected:
                    raise LocalIngestError(
                        f"SHA256SUMS mismatch for {zip_path.name}: "
                        f"expected {sha256_expected}, got {zip_sha256}"
                    )
                verified = True

            snap = _SnapshotRecord(
                snapshot_id=snapshot_id,
                archive_filename=zip_path.name,
                snapshot_zip_sha256=zip_sha256,
                sha256sums_verified=verified,
            )
            _emit(f"snapshot={snapshot_id} start archive={zip_path.name}")

            with zipfile.ZipFile(zip_path, "r") as zf:
                infos = sorted(
                    (info for info in zf.infolist() if not info.is_dir()),
                    key=lambda item: item.filename,
                )
                seen_keys_in_snap: set[str] = set()
                reused_count = 0
                parsed_count = 0

                for info in infos:
                    resource_key = PurePosixPath(info.filename).stem
                    if not resource_key:
                        raise LocalIngestError(f"Empty resource_key for member in {zip_path.name}")
                    if resource_key in seen_keys_in_snap:
                        raise LocalIngestError(
                            f"Duplicate resource_key {resource_key} in {zip_path.name}"
                        )
                    seen_keys_in_snap.add(resource_key)

                    cat_entry = catalog_index.get(resource_key)
                    if cat_entry is not None:
                        snap.matched_catalog_count += 1
                    else:
                        snap.unmatched_catalog_count += 1

                    existing_for_key = versions_by_key.get(resource_key)
                    if existing_for_key is not None:
                        member_sha256, member_size = _hash_zip_member(zf, info)
                        existing = existing_for_key.get(member_sha256)
                        if existing is not None:
                            existing.snapshot_ids.append(snapshot_id)
                            existing.last_snapshot_id = snapshot_id
                            existing.last_snapshot_order = order_idx
                            existing.source_zip = zip_path.name
                            reused_count += 1

                            snap.file_count += 1
                            snap.uncompressed_bytes += existing.file_size_bytes
                            snap.member_hashes[resource_key] = member_sha256
                            snap.member_content_hashes[resource_key] = existing.content_sha256
                            snap.member_sizes[resource_key] = existing.file_size_bytes
                            snap.member_parse_status[resource_key] = existing.parse_status
                            if existing.parse_status == "ok":
                                snap.parse_ok_count += 1
                            else:
                                snap.parse_error_count += 1
                                if existing.error_reason is not None:
                                    snap.error_reasons[existing.error_reason] += 1
                            if existing.parser_mode == "ijson_stream":
                                snap.parser_ijson_stream_count += 1
                            else:
                                snap.parser_json_loads_count += 1
                            continue

                        parsed = _read_and_parse_member(
                            zf,
                            info,
                            streaming_threshold_bytes=streaming_threshold_bytes,
                        )
                        if parsed.file_sha256 != member_sha256:
                            raise LocalIngestError(
                                f"Member hash changed mid-read for {resource_key} "
                                f"in {zip_path.name}"
                            )
                    else:
                        parsed = _read_and_parse_member(
                            zf,
                            info,
                            streaming_threshold_bytes=streaming_threshold_bytes,
                        )
                        member_sha256 = parsed.file_sha256
                        member_size = parsed.file_size_bytes
                    parsed_count += 1

                    content_sha256: str | None = None
                    char_count = 0
                    chunk_count = 0
                    if parsed.parse_status == "ok" and parsed.content is not None:
                        normalized = normalize_content_lossless(parsed.content)
                        content_sha256 = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                        char_count = len(normalized)
                        format_route = classify_format_route(
                            normalized,
                            has_formfeeds=parsed.has_formfeeds,
                        )
                        chunks = chunk_text(
                            normalized,
                            min_chars=min_chunk_chars,
                            max_chars=max_chunk_chars,
                        )
                        chunk_count = len(chunks)
                        if chunks:
                            chunk_writer.append_file_chunks(
                                rid=cat_entry.rid if cat_entry is not None else None,
                                resource_key=resource_key,
                                file_sha256=parsed.file_sha256,
                                chunks=chunks,
                            )
                    else:
                        format_route = "error"

                    version = _ResourceVersion(
                        rid=cat_entry.rid if cat_entry is not None else None,
                        resource_key=resource_key,
                        file_sha256=parsed.file_sha256,
                        content_sha256=content_sha256,
                        file_size_bytes=member_size,
                        snapshot_ids=[snapshot_id],
                        first_snapshot_id=snapshot_id,
                        last_snapshot_id=snapshot_id,
                        last_snapshot_order=order_idx,
                        in_catalog=cat_entry is not None,
                        pid=cat_entry.pid if cat_entry is not None else None,
                        org_name=cat_entry.org_name if cat_entry is not None else None,
                        license_category=(
                            cat_entry.license_category if cat_entry is not None else None
                        ),
                        allow_public=cat_entry.allow_public if cat_entry is not None else None,
                        char_count=char_count,
                        chunk_count=chunk_count,
                        official_token_count=(
                            cat_entry.official_token_count if cat_entry is not None else None
                        ),
                        catalog_hash=cat_entry.catalog_hash if cat_entry is not None else None,
                        format_route=format_route,
                        parse_status=parsed.parse_status,
                        error_reason=parsed.error_reason,
                        parser_mode=parsed.parser_mode,
                        source_zip=zip_path.name,
                    )
                    versions_by_id[(resource_key, member_sha256)] = version
                    versions_by_key.setdefault(resource_key, {})[member_sha256] = version

                    snap.file_count += 1
                    snap.uncompressed_bytes += member_size
                    snap.member_hashes[resource_key] = member_sha256
                    snap.member_content_hashes[resource_key] = content_sha256
                    snap.member_sizes[resource_key] = member_size
                    snap.member_parse_status[resource_key] = parsed.parse_status
                    if parsed.parse_status == "ok":
                        snap.parse_ok_count += 1
                    else:
                        snap.parse_error_count += 1
                        if parsed.error_reason is not None:
                            snap.error_reasons[parsed.error_reason] += 1
                    if parsed.parser_mode == "ijson_stream":
                        snap.parser_ijson_stream_count += 1
                    else:
                        snap.parser_json_loads_count += 1

            snapshots.append(snap)
            _emit(
                f"snapshot={snapshot_id} done files={snap.file_count} "
                f"parsed={parsed_count} reused={reused_count} "
                f"errors={snap.parse_error_count} chunks_total={chunk_writer.total_rows}"
            )

        chunk_writer.close()
    except Exception:
        with contextlib.suppress(Exception):
            chunk_writer.close()
        for tmp_path in (chunks_tmp, resources_tmp, duckdb_tmp):
            if tmp_path.exists():
                tmp_path.unlink()
        raise

    versions = list(versions_by_id.values())
    _write_resources_parquet(resources_tmp, versions)
    os.replace(chunks_tmp, chunks_final)
    os.replace(resources_tmp, resources_final)
    _write_duckdb_views(
        duckdb_tmp,
        resources_final_path=resources_final,
        chunks_final_path=chunks_final,
    )
    os.replace(duckdb_tmp, duckdb_final)

    generated_at = _utc_now_iso()
    manifest_payload = _build_manifest_payload(generated_at=generated_at, snapshots=snapshots)
    _atomic_write_json(manifest_final, manifest_payload, compact=True)

    transitions, byte_identical_pairs = _compute_transitions_and_identicals(snapshots)
    unique_keys = {v.resource_key for v in versions}
    matched_unique_keys = {v.resource_key for v in versions if v.in_catalog}
    latest_snap = snapshots[-1]
    catalog_keys = set(catalog_index)

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "latest_snapshot_id": latest_snap.snapshot_id,
        "snapshots": [
            {
                "snapshot_id": s.snapshot_id,
                "archive_filename": s.archive_filename,
                "snapshot_zip_sha256": s.snapshot_zip_sha256,
                "sha256sums_verified": s.sha256sums_verified,
                "file_count": s.file_count,
                "uncompressed_bytes": s.uncompressed_bytes,
                "matched_catalog_count": s.matched_catalog_count,
                "unmatched_catalog_count": s.unmatched_catalog_count,
                "catalog_match_ratio": (
                    round(s.matched_catalog_count / s.file_count, 6) if s.file_count else None
                ),
                "parse_ok_count": s.parse_ok_count,
                "parse_error_count": s.parse_error_count,
                "parser_json_loads_count": s.parser_json_loads_count,
                "parser_ijson_stream_count": s.parser_ijson_stream_count,
                "error_reasons": dict(sorted(s.error_reasons.items())),
            }
            for s in snapshots
        ],
        "byte_identical_pairs": byte_identical_pairs,
        "transitions": transitions,
        "totals": {
            "unique_resource_keys": len(unique_keys),
            "unique_file_versions": len(versions),
            "resources_rows": len(versions),
            "chunks_rows": chunk_writer.total_rows,
            "total_chars": sum(v.char_count for v in versions),
            "catalog_resources_total": catalog_total,
            "matched_catalog_unique_keys": len(matched_unique_keys),
            "unmatched_catalog_unique_keys": len(unique_keys - matched_unique_keys),
            "catalog_missing_from_latest_snapshot": len(
                catalog_keys - set(latest_snap.member_hashes)
            ),
            "format_routes": dict(sorted(Counter(v.format_route for v in versions).items())),
            "parse_statuses": dict(sorted(Counter(v.parse_status for v in versions).items())),
            "error_reasons": dict(
                sorted(
                    Counter(v.error_reason for v in versions if v.error_reason is not None).items()
                )
            ),
            "parser_modes": dict(sorted(Counter(v.parser_mode for v in versions).items())),
            "artifacts": {
                "resources_parquet_bytes": resources_final.stat().st_size,
                "chunks_parquet_bytes": chunks_final.stat().st_size,
                "duckdb_bytes": duckdb_final.stat().st_size,
                "manifest_json_bytes": manifest_final.stat().st_size,
            },
        },
    }
    _atomic_write_json(report_final, report, compact=False)
    _emit(f"done resources={len(versions)} chunks={chunk_writer.total_rows}")
    return report


def emit_progress_stderr(message: str) -> None:
    """Default stderr progress reporter (metadata counts only, zero corpus text)."""
    print(f"[local_ingest] {message}", file=sys.stderr, flush=True)
