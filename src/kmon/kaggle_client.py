from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
import webbrowser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kaggle.api.kaggle_api_extended import KaggleApi

_API_INSTANCE: KaggleApi | None = None

TERMINAL_STATUSES = {"COMPLETE", "ERROR", "CANCELLED"}
ACTIVE_STATUSES = {"QUEUED", "RUNNING", "CANCEL_REQUESTED"}


@dataclass
class KernelInfo:
    ref: str
    title: str
    last_run_time: datetime | None
    status: str = "UNKNOWN"
    failure_message: str | None = None
    url: str = ""

    def __post_init__(self) -> None:
        if not self.url and self.ref:
            self.url = f"https://www.kaggle.com/code/{self.ref}"


@dataclass
class KernelStatus:
    ref: str
    status: str
    failure_message: str | None
    fetched_at: datetime


@dataclass
class SubmissionInfo:
    file_name: str
    date: datetime | None
    description: str
    status: str
    public_score: str
    private_score: str
    error_description: str | None = None


def get_api() -> KaggleApi:
    global _API_INSTANCE
    if _API_INSTANCE is None:
        api = KaggleApi()
        api.authenticate()
        _API_INSTANCE = api
    return _API_INSTANCE


def normalize_status(raw: Any) -> str:
    if raw is None:
        return "UNKNOWN"
    if hasattr(raw, "name"):
        s = str(raw.name)
    else:
        s = str(raw)
    if "." in s:
        s = s.split(".")[-1]
    return s.strip().upper() or "UNKNOWN"


def parse_utc_datetime(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc)
        return val
    s = str(val).strip()
    if not s:
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
    ):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def detect_local_metadata(cwd: Path | None = None) -> tuple[dict[str, Any], Path] | None:
    base = cwd or Path.cwd()
    candidates = [
        base / "kernel-metadata.json",
        base / "kaggle_run" / "kernel-metadata.json",
        base / "kaggle" / "kernel-metadata.json",
    ]
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return data, path.parent
            except (json.JSONDecodeError, OSError):
                continue
    return None


def resolve_kernel_ref(ref: str | None = None, cwd: Path | None = None) -> str | None:
    if ref:
        return ref.strip()
    found = detect_local_metadata(cwd)
    if found:
        meta, _ = found
        kernel_id = meta.get("id")
        if isinstance(kernel_id, str) and kernel_id.strip():
            return kernel_id.strip()
    return None


def resolve_competition(comp: str | None = None, cwd: Path | None = None) -> str | None:
    if comp:
        return comp.strip()
    found = detect_local_metadata(cwd)
    if found:
        meta, _ = found
        sources = meta.get("competition_sources") or []
        if sources and isinstance(sources[0], str):
            return sources[0].strip()
    return None


class RateLimitError(Exception):
    """Raised when Kaggle API returns HTTP 429 Too Many Requests."""


def _is_rate_limited(exc: Exception) -> bool:
    s = str(exc)
    return "429" in s or "Too Many Requests" in s


def fetch_kernel_status(ref: str) -> KernelStatus:
    api = get_api()
    try:
        resp = api.kernels_status(ref)
    except Exception as exc:
        if _is_rate_limited(exc):
            raise RateLimitError(str(exc)) from exc
        raise
    status = normalize_status(getattr(resp, "status", None))
    fail_msg = getattr(resp, "failure_message", None) or getattr(resp, "failureMessage", None)
    if fail_msg:
        fail_msg = str(fail_msg).strip() or None
    return KernelStatus(
        ref=ref,
        status=status,
        failure_message=fail_msg,
        fetched_at=datetime.now().astimezone(),
    )


def fetch_kernel_last_run_time(ref: str) -> datetime | None:
    """Fetch lastRunTime (UTC) for a kernel from kernels_list, which reflects current run start time."""
    api = get_api()
    slug = ref.split("/")[-1]
    try:
        items = api.kernels_list(mine=True, search=slug, page_size=20) or []
        for k in items:
            if str(getattr(k, "ref", "") or "") == ref:
                return parse_utc_datetime(getattr(k, "last_run_time", None))
        # Fallback without search filter
        items = api.kernels_list(mine=True, page_size=50) or []
        for k in items:
            if str(getattr(k, "ref", "") or "") == ref:
                return parse_utc_datetime(getattr(k, "last_run_time", None))
    except Exception:
        return None
    return None


def fetch_kernels_with_status(
    limit: int = 10,
    search: str | None = None,
    cached: dict[str, KernelInfo] | None = None,
    force_all: bool = False,
) -> tuple[list[KernelInfo], bool]:
    """Fetch recent kernels and their statuses, reusing cached terminal statuses to avoid 429 rate limits.

    Returns (kernels, rate_limited).
    """
    api = get_api()
    kwargs: dict[str, Any] = {"mine": True, "page_size": max(1, min(limit, 100))}
    if search:
        kwargs["search"] = search
    try:
        raw_kernels = api.kernels_list(**kwargs) or []
    except Exception as exc:
        if _is_rate_limited(exc):
            raise RateLimitError(str(exc)) from exc
        raise

    cache = cached or {}
    now_utc = datetime.now(timezone.utc)
    local_ref = resolve_kernel_ref(None)
    kernels: list[KernelInfo] = []
    to_poll: list[KernelInfo] = []

    for idx, k in enumerate(raw_kernels[:limit]):
        ref = str(getattr(k, "ref", "") or "")
        title = str(getattr(k, "title", "") or ref)
        last_run = parse_utc_datetime(getattr(k, "last_run_time", None))
        prev = cache.get(ref)

        is_recent = last_run is not None and (now_utc - last_run).total_seconds() < 48 * 3600
        should_poll = force_all or (ref == local_ref) or idx == 0 or is_recent

        # Reuse cached terminal status if last_run_time did not change
        if (
            not force_all
            and prev is not None
            and prev.status in (TERMINAL_STATUSES | {"NO_RUN"})
            and prev.last_run_time == last_run
        ):
            info = KernelInfo(
                ref=ref,
                title=title,
                last_run_time=last_run,
                status=prev.status,
                failure_message=prev.failure_message,
            )
            kernels.append(info)
        elif not should_poll:
            info = KernelInfo(
                ref=ref,
                title=title,
                last_run_time=last_run,
                status=prev.status if prev else "COMPLETE",
                failure_message=prev.failure_message if prev else None,
            )
            kernels.append(info)
        else:
            info = KernelInfo(
                ref=ref,
                title=title,
                last_run_time=last_run,
                status=prev.status if prev else "UNKNOWN",
                failure_message=prev.failure_message if prev else None,
            )
            kernels.append(info)
            to_poll.append(info)

    if not to_poll:
        return kernels, False

    rate_limited = False
    for kinfo in to_poll:
        try:
            st = fetch_kernel_status(kinfo.ref)
            kinfo.status = st.status
            kinfo.failure_message = st.failure_message
        except RateLimitError:
            rate_limited = True
            break
        except Exception as exc:
            err_str = str(exc)
            if "404" in err_str:
                kinfo.status = "NO_RUN"
                kinfo.failure_message = None
            else:
                kinfo.status = "ERROR"
                kinfo.failure_message = err_str.splitlines()[0][:120]

    return kernels, rate_limited


def download_output(ref: str, dest_dir: Path, force: bool = True) -> list[Path]:
    api = get_api()
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_files, _ = api.kernels_output(ref, path=str(dest_dir), force=force, quiet=True)
    paths: list[Path] = []
    for f in out_files or []:
        p = Path(f)
        if p.exists():
            paths.append(p)
    # Fallback: scan directory in case SDK didn't list log files
    if not paths:
        paths = sorted(p for p in dest_dir.rglob("*") if p.is_file())
    return paths


def fetch_log_text(ref: str) -> tuple[str | None, str]:
    with tempfile.TemporaryDirectory(prefix="kmon_log_") as tmp:
        tmp_path = Path(tmp)
        api = get_api()
        api.kernels_output(ref, path=str(tmp_path), force=True, quiet=True)
        log_files = sorted(tmp_path.glob("*.log"))
        if not log_files:
            log_files = sorted(tmp_path.rglob("*.log"))
        if not log_files:
            return None, ""
        log_file = log_files[0]
        return log_file.name, log_file.read_text(encoding="utf-8", errors="replace")


def push_kernel(folder: Path, sync_parent_code: bool = True) -> tuple[str, str | None]:
    meta_file = folder / "kernel-metadata.json"
    if not meta_file.is_file():
        raise FileNotFoundError(f"kernel-metadata.json not found in {folder}")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    ref = str(meta.get("id") or "")
    code_file = meta.get("code_file")
    if sync_parent_code and code_file:
        parent_code = folder.parent / code_file
        local_code = folder / code_file
        if parent_code.is_file() and parent_code.resolve() != local_code.resolve():
            if not local_code.exists() or parent_code.stat().st_mtime > local_code.stat().st_mtime:
                shutil.copy2(parent_code, local_code)

    api = get_api()
    resp = api.kernels_push(str(folder))
    url = getattr(resp, "url", None)
    return ref, url


def restart_kernel(
    ref: str | None = None,
    sync_parent_code: bool = True,
) -> tuple[str, str | None, str]:
    """Restart a kernel by re-pushing local files (if matching local metadata) or pull+push remote."""
    found = detect_local_metadata()
    if found:
        meta, folder = found
        local_id = str(meta.get("id") or "").strip()
        if ref is None or (local_id and ref.strip() == local_id):
            pushed_ref, url = push_kernel(folder, sync_parent_code=sync_parent_code)
            return pushed_ref, url, "local"

    if not ref:
        raise FileNotFoundError(
            "kernel-metadata.json not found locally and no kernel ref was specified."
        )

    api = get_api()
    with tempfile.TemporaryDirectory(prefix="kmon_restart_") as tmp:
        api.kernels_pull(ref.strip(), path=tmp, metadata=True, quiet=True)
        resp = api.kernels_push(tmp)
        url = getattr(resp, "url", None)
    return ref.strip(), url, "remote"


def _parse_proto_seconds(val: Any) -> float:
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if hasattr(val, "seconds"):
        return float(val.seconds) + float(getattr(val, "nanos", 0)) / 1e9
    s = str(val).strip().rstrip("s")
    # Handle malformed strings like "2044.25.0"
    parts = s.split(".")
    if len(parts) >= 2:
        s = f"{parts[0]}.{parts[1]}"
    try:
        return float(s)
    except ValueError:
        return 0.0


def fetch_quota() -> dict[str, Any]:
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetAcceleratorQuotaStatisticsRequest,
    )

    api = get_api()
    with api.build_kaggle_client() as client:
        resp = client.kernels.kernels_api_client.get_accelerator_quota_statistics(
            ApiGetAcceleratorQuotaStatisticsRequest()
        )
    data = json.loads(resp.to_json())
    gpu = data.get("gpuQuota") or {}
    tpu = data.get("tpuQuota") or {}
    return {
        "refresh_time": parse_utc_datetime(data.get("quotaRefreshTime")),
        "gpu": {
            "used": _parse_proto_seconds(gpu.get("timeUsed")),
            "reserved": _parse_proto_seconds(gpu.get("timeReserved")),
            "total": _parse_proto_seconds(gpu.get("totalTimeAllowed")),
        },
        "tpu": {
            "used": _parse_proto_seconds(tpu.get("timeUsed")),
            "reserved": _parse_proto_seconds(tpu.get("timeReserved")),
            "total": _parse_proto_seconds(tpu.get("totalTimeAllowed")),
        },
    }


def fetch_submissions(competition: str) -> list[SubmissionInfo]:
    api = get_api()
    raw = api.competition_submissions(competition) or []
    subs: list[SubmissionInfo] = []
    for s in raw:
        subs.append(
            SubmissionInfo(
                file_name=str(getattr(s, "file_name", None) or getattr(s, "fileName", "") or ""),
                date=parse_utc_datetime(getattr(s, "date", None)),
                description=str(getattr(s, "description", "") or ""),
                status=normalize_status(getattr(s, "status", None)),
                public_score=str(getattr(s, "public_score", None) or getattr(s, "publicScore", "") or "—"),
                private_score=str(getattr(s, "private_score", None) or getattr(s, "privateScore", "") or "—"),
                error_description=getattr(s, "error_description", None) or getattr(s, "errorDescription", None),
            )
        )
    return subs


def send_notification(title: str, message: str) -> None:
    try:
        # Terminal bell
        print("\a", end="", flush=True)
    except Exception:
        pass
    if platform.system() == "Darwin":
        safe_title = title.replace('"', '\\"')
        safe_msg = message.replace('"', '\\"')
        script = f'display notification "{safe_msg}" with title "{safe_title}" sound name "Glass"'
        try:
            subprocess.run(["osascript", "-e", script], check=False, capture_output=True, timeout=5)
        except Exception:
            pass


def open_in_browser(url: str) -> None:
    webbrowser.open(url)
