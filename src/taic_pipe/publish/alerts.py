"""Local lag, removal anomaly, and sync failure GitHub Issue alerting (TAI-693).

Deduplicates alerts by embedding stable HTML comment markers inside issue
bodies so repeated runs update or skip an existing open issue instead of
spamming new issues. All candidate issue bodies pass
``scan_public_record_for_pii()`` before calling the GitHub API.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import httpx

from taic_pipe.pii import scan_public_record_for_pii
from taic_pipe.publish.removals import (
    ANOMALY_REMOVED_DATASETS_THRESHOLD,
    ANOMALY_REMOVED_TOKEN_RATIO_THRESHOLD,
)

DEFAULT_LAG_TOKEN_RATIO_THRESHOLD: Final[float] = 0.05
DEFAULT_GITHUB_REPO: Final[str] = "taiwaneval/taic-medallion-pipeline"
DEFAULT_GITHUB_API_ROOT: Final[str] = "https://api.github.com"

LAG_ISSUE_MARKER: Final[str] = "<!-- taic-alert:local-lag -->"
REMOVAL_ANOMALY_ISSUE_MARKER: Final[str] = "<!-- taic-alert:removal-anomaly -->"
FAILURE_ISSUE_MARKER: Final[str] = "<!-- taic-alert:sync-failure -->"

HASH_ALIGNMENT_NOTE: Final[str] = (
    "hash_mismatches_count is NOT yet aligned: upstream catalog.hash is 40-char SHA-1 "
    "while local_snapshot_manifest.json stores 64-char file_sha256/content_sha256. "
    "Lag alerting relies strictly on missing_official_token_ratio by resource_key."
)


class GitHubAlertError(RuntimeError):
    """Raised when sending or updating a GitHub alert issue fails."""


def _pct(ratio: float | None) -> str:
    if ratio is None:
        return "N/A"
    return f"{ratio * 100:.2f}%"


def _find_matching_intervals(
    removals_payload: Mapping[str, Any] | None,
    target_snapshot_to: str | None,
) -> list[dict[str, Any]]:
    if removals_payload is None:
        return []
    raw_intervals = removals_payload.get("intervals")
    if not isinstance(raw_intervals, list):
        return []
    matched: list[dict[str, Any]] = []
    for item in raw_intervals:
        if not isinstance(item, Mapping):
            continue
        if target_snapshot_to is None or item.get("snapshot_to") == target_snapshot_to:
            matched.append(dict(item))
    return matched


def _format_local_lag_section(
    local_lag: Mapping[str, Any] | None,
    *,
    lag_threshold: float,
) -> str:
    if local_lag is None:
        return (
            "### 本機快照落後狀態\n\n"
            "- 本次未提供 `local_snapshot_manifest.json.gz`，無法計算落後量。"
        )
    missing_ratio = local_lag.get("missing_official_token_ratio")
    ratio_val = (
        float(missing_ratio)
        if isinstance(missing_ratio, (int, float)) and not isinstance(missing_ratio, bool)
        else None
    )
    lines = [
        "### 本機快照落後狀態（依 `resource_key`）",
        "",
        f"- `missing_official_token_ratio`: **{_pct(ratio_val)}**（門檻：{_pct(lag_threshold)}）",
        f"- `missing_official_token_count`: `{local_lag.get('missing_official_token_count')}`",
        f"- `missing_files_count`: `{local_lag.get('missing_files_count')}`",
        f"- `catalog_resources_total`: `{local_lag.get('catalog_resources_total')}`",
        f"- `local_files_total`: `{local_lag.get('local_files_total')}`",
        f"- `hash_mismatches_count`: `{local_lag.get('hash_mismatches_count')}` "
        "（註：尚未對齊，僅作紀錄）",
        "",
        f"> **限制說明：** {HASH_ALIGNMENT_NOTE}",
        "",
        "### 移除附註（不混入 5% 重抓門檻）",
        "",
        f"- `local_superseded_count`（換 ID 重傳）: `{local_lag.get('local_superseded_count', 0)}`",
        f"- `local_removed_count`（本機有、公開目錄已不再出現）: "
        f"`{local_lag.get('local_removed_count', 0)}`",
    ]
    return "\n".join(lines)


def _format_removal_anomaly_section(
    anomaly_intervals: Sequence[Mapping[str, Any]],
    *,
    detail_fetch_errors_count: int,
    detail_fetch_errors_by_code: Mapping[str, Any],
) -> str:
    lines = [
        "### 異常下架警示（僅陳述可觀測事實，不推斷下架原因）",
        "",
    ]
    for iv in anomaly_intervals:
        counts = iv.get("counts", {})
        tok_sum = iv.get("removed_token_summary", {})
        flags = iv.get("anomaly_flags", {})
        reasons: list[str] = []
        if flags.get("dataset_removed_ge_threshold"):
            reasons.append(f"`dataset_removed` = {counts.get('dataset_removed')}（≥ 門檻）")
        if flags.get("removed_token_share_gt_threshold"):
            ds_sh = _pct(tok_sum.get("dataset_removed_official_token_share"))
            res_sh = _pct(tok_sum.get("resource_removed_official_token_share"))
            reasons.append(f"移除 token 占比 dataset={ds_sh} / resource={res_sh}（> 門檻）")
        if flags.get("license_tightening_detected"):
            reasons.append(f"開放→非開放授權收緊 = {counts.get('license_tightening')} 筆")

        lines.append(
            f"- 區間 `{iv.get('snapshot_from')}` → `{iv.get('snapshot_to')}` "
            f"（`{iv.get('comparability')}`）：" + "；".join(reasons)
        )
        lines.append(
            f"  - `dataset_removed`: `{counts.get('dataset_removed', 0)}`, "
            f"`resource_removed`: `{counts.get('resource_removed', 0)}`, "
            f"`resource_superseded`: `{counts.get('resource_superseded', 0)}`, "
            f"`dataset_license_changed`: `{counts.get('dataset_license_changed', 0)}`"
        )
        ds_tok = tok_sum.get("dataset_removed_official_token_count")
        ds_miss = tok_sum.get("dataset_removed_records_missing_tokens", 0)
        lines.append(
            f"  - 移除資料集官方 token 總和: `{ds_tok if ds_tok is not None else 'null'}`"
            f"（缺失 token 紀錄數: `{ds_miss}`）"
        )
        top_orgs = (iv.get("dataset_removed_by_org") or [])[:5]
        if top_orgs:
            org_text = ", ".join(f"{o['org_name']} ({o['count']})" for o in top_orgs)
            lines.append(f"  - 前五大受影響機關（僅目錄清單消失筆數）: {org_text}")

    lines.append("")
    if detail_fetch_errors_count:
        err_desc = ", ".join(f"{k}={v}" for k, v in sorted(detail_fetch_errors_by_code.items()))
        lines.append(
            f"- 分開標記：`dataset.info` HTTP 錯誤（非 `dataset_removed`）共 "
            f"`{detail_fetch_errors_count}` 筆（{err_desc}）。"
        )
    else:
        lines.append("- 分開標記：`dataset.info` HTTP 錯誤（非 `dataset_removed`）共 `0` 筆。")
    lines.append(
        "- 若 `dataset.search.export` 單次驟降 > 10%，由 `TAI-689` 斷路器直接中止且不覆寫舊檔。"
    )
    return "\n".join(lines)


def evaluate_alerts(
    telemetry_payload: Mapping[str, Any],
    removals_payload: Mapping[str, Any] | None = None,
    *,
    lag_threshold: float = DEFAULT_LAG_TOKEN_RATIO_THRESHOLD,
    removal_count_threshold: int = ANOMALY_REMOVED_DATASETS_THRESHOLD,
    removal_token_ratio_threshold: float = ANOMALY_REMOVED_TOKEN_RATIO_THRESHOLD,
    failure_message: str | None = None,
    target_snapshot_to: str | None = None,
) -> dict[str, Any]:
    """Evaluate lag, removal anomaly, and failure alert triggers."""
    as_of = str(telemetry_payload.get("as_of") or "unknown")
    local_lag_raw = telemetry_payload.get("local_lag")
    local_lag = dict(local_lag_raw) if isinstance(local_lag_raw, Mapping) else None

    missing_ratio: float | None = None
    if local_lag is not None:
        raw_ratio = local_lag.get("missing_official_token_ratio")
        if isinstance(raw_ratio, (int, float)) and not isinstance(raw_ratio, bool):
            missing_ratio = float(raw_ratio)
    lag_triggered = missing_ratio is not None and missing_ratio > lag_threshold

    snapshot_target = target_snapshot_to if target_snapshot_to is not None else as_of
    candidate_intervals = _find_matching_intervals(removals_payload, snapshot_target)
    anomaly_intervals: list[dict[str, Any]] = []
    for iv in candidate_intervals:
        counts = iv.get("counts", {})
        tok_sum = iv.get("removed_token_summary", {})
        ds_removed_n = int(counts.get("dataset_removed") or 0)
        ds_share = tok_sum.get("dataset_removed_official_token_share")
        res_share = tok_sum.get("resource_removed_official_token_share")
        tight_n = int(counts.get("license_tightening") or 0)

        ds_ge = ds_removed_n >= removal_count_threshold
        tok_gt = (
            isinstance(ds_share, (int, float)) and ds_share > removal_token_ratio_threshold
        ) or (isinstance(res_share, (int, float)) and res_share > removal_token_ratio_threshold)
        tight = tight_n > 0
        if ds_ge or tok_gt or tight:
            enriched = dict(iv)
            enriched["anomaly_flags"] = {
                "dataset_removed_ge_threshold": ds_ge,
                "removed_token_share_gt_threshold": tok_gt,
                "license_tightening_detected": tight,
                "any_triggered": True,
                "thresholds": {
                    "dataset_removed_count": removal_count_threshold,
                    "removed_token_ratio": removal_token_ratio_threshold,
                },
            }
            anomaly_intervals.append(enriched)

    removal_anomaly_triggered = bool(anomaly_intervals)
    failure_triggered = bool(failure_message and failure_message.strip())

    detail_errors_count = 0
    detail_errors_by_code: dict[str, Any] = {}
    if removals_payload is not None and isinstance(removals_payload.get("summary"), Mapping):
        summary = removals_payload["summary"]
        detail_errors_count = int(summary.get("detail_fetch_errors_count") or 0)
        raw_codes = summary.get("detail_fetch_errors_by_code")
        if isinstance(raw_codes, Mapping):
            detail_errors_by_code = dict(raw_codes)

    issues_to_notify: list[dict[str, str]] = []
    if failure_triggered:
        clean_err = (failure_message or "").strip()
        body = "\n\n".join(
            [
                FAILURE_ISSUE_MARKER,
                f"## TAIC 每日同步失敗／斷路器告警（`as_of: {as_of}`）",
                f"錯誤摘要：`{clean_err}`",
                "既有 `telemetry.json`、`removals_log.json` 與 HF 檔案未被覆寫。",
            ]
        )
        issues_to_notify.append(
            {
                "kind": "sync_failure",
                "marker": FAILURE_ISSUE_MARKER,
                "title": "[TAIC Alert] 每日目錄同步失敗／斷路器中止",
                "body": body,
            }
        )

    if lag_triggered:
        sections = [
            LAG_ISSUE_MARKER,
            f"## TAIC 本機快照落後超過門檻（`as_of: {as_of}`）",
            _format_local_lag_section(local_lag, lag_threshold=lag_threshold),
        ]
        if removal_anomaly_triggered:
            sections.append(
                _format_removal_anomaly_section(
                    anomaly_intervals,
                    detail_fetch_errors_count=detail_errors_count,
                    detail_fetch_errors_by_code=detail_errors_by_code,
                )
            )
        issues_to_notify.append(
            {
                "kind": "local_lag",
                "marker": LAG_ISSUE_MARKER,
                "title": (
                    "[TAIC Alert] 本機快照落後超過 "
                    f"{_pct(lag_threshold)}（目前 {_pct(missing_ratio)}）"
                ),
                "body": "\n\n".join(sections),
            }
        )
    elif removal_anomaly_triggered:
        sections = [
            REMOVAL_ANOMALY_ISSUE_MARKER,
            f"## TAIC 異常下架／授權收緊警示（`as_of: {as_of}`）",
            _format_removal_anomaly_section(
                anomaly_intervals,
                detail_fetch_errors_count=detail_errors_count,
                detail_fetch_errors_by_code=detail_errors_by_code,
            ),
            _format_local_lag_section(local_lag, lag_threshold=lag_threshold),
        ]
        issues_to_notify.append(
            {
                "kind": "removal_anomaly",
                "marker": REMOVAL_ANOMALY_ISSUE_MARKER,
                "title": f"[TAIC Alert] 異常下架或授權收緊警示（{as_of}）",
                "body": "\n\n".join(sections),
            }
        )

    for issue in issues_to_notify:
        scan_public_record_for_pii({"title": issue["title"], "body": issue["body"]})

    return {
        "as_of": as_of,
        "target_snapshot_to": snapshot_target,
        "lag_threshold": lag_threshold,
        "missing_official_token_ratio": missing_ratio,
        "lag_triggered": lag_triggered,
        "local_superseded_count": int((local_lag or {}).get("local_superseded_count") or 0),
        "local_removed_count": int((local_lag or {}).get("local_removed_count") or 0),
        "hash_mismatches_count": int((local_lag or {}).get("hash_mismatches_count") or 0),
        "hash_alignment_note": HASH_ALIGNMENT_NOTE,
        "removal_anomaly_triggered": removal_anomaly_triggered,
        "anomaly_intervals_count": len(anomaly_intervals),
        "failure_triggered": failure_triggered,
        "should_notify": bool(issues_to_notify),
        "issues_to_notify": issues_to_notify,
    }


class GitHubIssueClient:
    """Minimal REST client for deduplicated GitHub alert issues."""

    def __init__(
        self,
        *,
        repo: str = DEFAULT_GITHUB_REPO,
        token: str,
        api_root: str = DEFAULT_GITHUB_API_ROOT,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.repo = repo
        self._api_root = api_root.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "taiwaneval-taic-pipe/0.1",
            },
            timeout=timeout,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def list_open_issues(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        page = 1
        while True:
            resp = self._client.get(
                f"{self._api_root}/repos/{self.repo}/issues",
                params={"state": "open", "per_page": 100, "page": page},
            )
            if resp.status_code != 200:
                raise GitHubAlertError(f"Failed to list GitHub issues (HTTP {resp.status_code})")
            batch = resp.json()
            if not isinstance(batch, list):
                raise GitHubAlertError("GitHub issues API returned non-list payload")
            for item in batch:
                if isinstance(item, Mapping) and "pull_request" not in item:
                    results.append(dict(item))
            if len(batch) < 100:
                break
            page += 1
        return results

    def create_issue(
        self,
        *,
        title: str,
        body: str,
        labels: Sequence[str] = (),
    ) -> dict[str, Any]:
        scan_public_record_for_pii({"title": title, "body": body})
        payload: dict[str, Any] = {"title": title, "body": body}
        if labels:
            payload["labels"] = list(labels)
        resp = self._client.post(
            f"{self._api_root}/repos/{self.repo}/issues",
            json=payload,
        )
        if resp.status_code not in {200, 201}:
            raise GitHubAlertError(f"Failed to create GitHub issue (HTTP {resp.status_code})")
        return dict(resp.json())

    def update_issue(
        self,
        *,
        issue_number: int,
        title: str,
        body: str,
    ) -> dict[str, Any]:
        scan_public_record_for_pii({"title": title, "body": body})
        resp = self._client.patch(
            f"{self._api_root}/repos/{self.repo}/issues/{issue_number}",
            json={"title": title, "body": body},
        )
        if resp.status_code != 200:
            raise GitHubAlertError(
                f"Failed to update GitHub issue #{issue_number} (HTTP {resp.status_code})"
            )
        return dict(resp.json())


def notify_github_issues(
    evaluation: Mapping[str, Any],
    *,
    github_client: GitHubIssueClient | None,
    labels: Sequence[str] = (),
    update_existing: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Open, update, or skip GitHub issues according to ``evaluation``."""
    planned = list(evaluation.get("issues_to_notify") or [])
    if not planned:
        return {"actions": [], "dry_run": dry_run}

    if dry_run:
        return {
            "dry_run": True,
            "actions": [
                {
                    "kind": item["kind"],
                    "action": "dry_run_would_notify",
                    "marker": item["marker"],
                    "title": item["title"],
                }
                for item in planned
            ],
        }

    if github_client is None:
        raise GitHubAlertError("GitHub client or token is required when not in --dry-run mode")

    open_issues = github_client.list_open_issues()
    actions: list[dict[str, Any]] = []

    for item in planned:
        marker = str(item["marker"])
        title = str(item["title"])
        body = str(item["body"])
        scan_public_record_for_pii({"title": title, "body": body})

        existing: dict[str, Any] | None = None
        for issue in open_issues:
            existing_body = str(issue.get("body") or "")
            if marker in existing_body:
                existing = issue
                break

        if existing is None:
            created = github_client.create_issue(title=title, body=body, labels=labels)
            actions.append(
                {
                    "kind": item["kind"],
                    "action": "created",
                    "issue_number": created.get("number"),
                    "title": title,
                }
            )
        elif update_existing and (
            str(existing.get("body") or "") != body or str(existing.get("title") or "") != title
        ):
            issue_num = int(existing["number"])
            github_client.update_issue(issue_number=issue_num, title=title, body=body)
            actions.append(
                {
                    "kind": item["kind"],
                    "action": "updated",
                    "issue_number": issue_num,
                    "title": title,
                }
            )
        else:
            actions.append(
                {
                    "kind": item["kind"],
                    "action": "skipped_existing",
                    "issue_number": existing.get("number"),
                    "title": title,
                }
            )

    return {"dry_run": False, "actions": actions}
