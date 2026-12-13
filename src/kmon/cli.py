from __future__ import annotations

import os
import select
import sys
import termios
import time
import tty
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import click
from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import __version__
from .kaggle_client import (
    ACTIVE_STATUSES,
    TERMINAL_STATUSES,
    KernelInfo,
    RateLimitError,
    default_output_dir,
    detect_local_kernels,
    detect_local_metadata,
    download_output,
    fetch_kernel_last_run_time,
    fetch_kernel_status,
    fetch_kernels_with_status,
    fetch_local_kernels_with_status,
    fetch_log_text,
    fetch_quota,
    fetch_submissions,
    find_local_kernel_by_ref,
    open_in_browser,
    push_kernel,
    resolve_competition,
    resolve_kernel_ref,
    restart_kernel,
    send_notification,
)
from .ui import (
    format_duration,
    format_size,
    format_status,
    render_dashboard,
    render_logs_panel,
    render_quota_table,
    render_submissions_table,
    render_subview,
    render_watch_panel,
)

console = Console()


@contextmanager
def raw_terminal_if_tty() -> Iterator[bool]:
    if not sys.stdin.isatty():
        yield False
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield True
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def read_key_nonblocking(timeout: float = 0.2) -> str | None:
    if not sys.stdin.isatty():
        time.sleep(timeout)
        return None
    fd = sys.stdin.fileno()
    rlist, _, _ = select.select([fd], [], [], timeout)
    if not rlist:
        return None
    raw = os.read(fd, 1)
    if not raw:
        return None
    ch = raw.decode("utf-8", errors="ignore")
    if ch == "\x1b":
        # Check if more bytes follow immediately (escape sequence vs plain Esc)
        r2, _, _ = select.select([fd], [], [], 0.05)
        if not r2:
            return "ESC"
        seq = os.read(fd, 1).decode("utf-8", errors="ignore")
        if seq in ("[", "O"):
            r3, _, _ = select.select([fd], [], [], 0.05)
            if not r3:
                return "ESC"
            code = os.read(fd, 1).decode("utf-8", errors="ignore")
            if code == "A":
                return "UP"
            if code == "B":
                return "DOWN"
            if code == "C":
                return "RIGHT"
            if code == "D":
                return "LEFT"
            if code in ("5", "6"):
                r4, _, _ = select.select([fd], [], [], 0.03)
                if r4:
                    os.read(fd, 1)
                return "PGUP" if code == "5" else "PGDN"
            # Drain any remaining bytes of an unknown CSI sequence (e.g. modified keys)
            while select.select([fd], [], [], 0.01)[0]:
                b = os.read(fd, 1)
                if b and (0x40 <= b[0] <= 0x7E):
                    break
            return None
        return "ESC"
    if ch in ("\r", "\n"):
        return "ENTER"
    if ch in ("\x7f", "\x08"):
        return "BACKSPACE"
    return ch


def _require_ref(ref: str | None) -> str:
    resolved = resolve_kernel_ref(ref)
    if not resolved:
        console.print(
            "[bold red]Error:[/] Could not determine kernel ref.\n"
            "Pass it explicitly (e.g. [cyan]kmon watch user/kernel-slug[/]) "
            "or run inside a directory containing [cyan]kernel-metadata.json[/] "
            "(or [cyan]kaggle_run/kernel-metadata.json[/])."
        )
        raise SystemExit(1)
    return resolved


def _print_downloaded_files(files: list[Path], dest_dir: Path) -> None:
    if not files:
        console.print(f"[yellow]No output files found in {dest_dir}[/]")
        return
    table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("File")
    table.add_column("Size", justify="right", style="cyan")
    for p in files:
        try:
            rel = p.relative_to(dest_dir)
        except ValueError:
            rel = p
        size = format_size(p.stat().st_size) if p.exists() else "—"
        table.add_row(str(rel), size)
    console.print(table)


def _run_watch_standalone(
    ref: str,
    interval: int = 10,
    download_dir: Path | None = None,
    notify: bool = True,
) -> int:
    watch_start_ts = time.monotonic()
    run_started_at: datetime | None = fetch_kernel_last_run_time(ref)
    last_status: str | None = None
    failure_msg: str | None = None
    status_note: str | None = None
    last_checked: datetime | None = None
    history: list[tuple[datetime, str]] = []
    next_poll_at = 0.0
    backoff = 60

    try:
        with raw_terminal_if_tty() as is_tty:
            with Live(console=console, refresh_per_second=2, transient=False) as live:
                while True:
                    now_mono = time.monotonic()
                    if now_mono >= next_poll_at:
                        try:
                            st = fetch_kernel_status(ref)
                            last_checked = st.fetched_at
                            failure_msg = st.failure_message
                            backoff = 60
                            if status_note and status_note.startswith("Rate limited"):
                                status_note = None
                            if st.status != last_status:
                                prev_status = last_status
                                last_status = st.status
                                history.append((st.fetched_at, st.status))
                                if prev_status is not None or run_started_at is None:
                                    updated_start = fetch_kernel_last_run_time(ref)
                                    run_started_at = updated_start or datetime.now(timezone.utc)
                            next_poll_at = now_mono + interval
                        except RateLimitError:
                            status_note = f"Rate limited (429) — retrying in {backoff}s"
                            next_poll_at = now_mono + backoff
                            backoff = min(300, backoff * 2)
                        except Exception as exc:
                            failure_msg = f"Poll error: {exc}"
                            next_poll_at = now_mono + interval

                    cur_status = last_status or "UNKNOWN"
                    run_elapsed: float | None = None
                    if run_started_at is not None:
                        run_elapsed = max(
                            0.0, (datetime.now(timezone.utc) - run_started_at).total_seconds()
                        )
                    panel = render_watch_panel(
                        ref=ref,
                        status=cur_status,
                        failure_msg=failure_msg,
                        run_elapsed_sec=run_elapsed,
                        run_started_at=run_started_at,
                        watch_elapsed_sec=now_mono - watch_start_ts,
                        history=history,
                        interval=interval,
                        auto_download_dir=download_dir,
                        notify=notify,
                        last_checked=last_checked,
                        from_menu=False,
                        status_note=status_note,
                    )
                    live.update(panel)

                    if cur_status in TERMINAL_STATUSES:
                        break

                    key = read_key_nonblocking(0.25) if is_tty else None
                    if not is_tty:
                        time.sleep(0.25)
                    if not key:
                        continue

                    if key in ("q", "Q", "\x03"):
                        console.print("\n[dim]Stopped watching.[/]")
                        return 130
                    elif key in ("o", "O"):
                        open_in_browser(f"https://www.kaggle.com/code/{ref}")
                        status_note = "Opened in browser"
                    elif key == "p":
                        dest_dir = default_output_dir(ref)
                        status_note = f"Downloading outputs to {dest_dir}/..."
                        live.update(
                            render_watch_panel(
                                ref=ref,
                                status=cur_status,
                                failure_msg=failure_msg,
                                run_elapsed_sec=run_elapsed,
                                run_started_at=run_started_at,
                                watch_elapsed_sec=now_mono - watch_start_ts,
                                history=history,
                                interval=interval,
                                auto_download_dir=download_dir,
                                notify=notify,
                                last_checked=last_checked,
                                from_menu=False,
                                status_note=status_note,
                            )
                        )
                        try:
                            files = download_output(ref, dest_dir, force=True)
                            status_note = f"Downloaded {len(files)} file(s) to {dest_dir}/"
                        except Exception as exc:
                            status_note = f"Pull failed: {exc}"
                    elif key == "R":
                        try:
                            restart_kernel(ref, sync_parent_code=True)
                            now_dt = datetime.now().astimezone()
                            watch_start_ts = time.monotonic()
                            run_started_at = datetime.now(timezone.utc)
                            last_status = "QUEUED"
                            failure_msg = None
                            status_note = "Restarted kernel"
                            history.append((now_dt, "QUEUED"))
                            next_poll_at = time.monotonic() + 2.0
                        except Exception as exc:
                            failure_msg = f"Restart failed: {exc}"
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped watching.[/]")
        return 130

    cur_status = last_status or "UNKNOWN"
    if notify:
        if cur_status == "COMPLETE":
            send_notification("Kaggle Run Complete", f"{ref} finished successfully")
        elif cur_status == "ERROR":
            msg = failure_msg or "Kernel failed with an error"
            send_notification("Kaggle Run Failed", f"{ref}: {msg[:120]}")
        else:
            send_notification("Kaggle Run Ended", f"{ref}: {cur_status}")

    if download_dir is not None:
        console.print(f"\nDownloading output to [cyan]{download_dir}[/]...")
        try:
            files = download_output(ref, download_dir, force=True)
            _print_downloaded_files(files, download_dir)
        except Exception as exc:
            console.print(f"[bold red]Download failed:[/] {exc}")

    return 0 if cur_status == "COMPLETE" else 1


def _run_interactive_tui(
    limit: int,
    interval: int,
    search: str | None,
    show_all: bool = False,
) -> None:
    local_kernels = detect_local_kernels()
    local_ref = local_kernels[0].ref if local_kernels else None
    local_comp = resolve_competition(None)
    project_mode = (not show_all) and bool(local_kernels)

    # View state machine: "dash" | "watch" | "logs" | "quota" | "subs"
    view = "dash"
    prev_view = "dash"

    # Dashboard state
    kernels: list[KernelInfo] = []
    kernel_cache: dict[str, KernelInfo] = {}
    selected_idx = 0
    dash_last_updated: datetime | None = None
    dash_next_poll = 0.0
    dash_force_refresh = False
    dash_note: str | None = "Scanning local kernels..." if project_mode else "Fetching Kaggle kernels..."
    dash_backoff = 60

    # Watch view state
    w_ref: str = ""
    w_watch_start = 0.0
    w_run_started_at: datetime | None = None
    w_last_status: str | None = None
    w_failure_msg: str | None = None
    w_note: str | None = None
    w_last_checked: datetime | None = None
    w_history: list[tuple[datetime, str]] = []
    w_next_poll = 0.0
    w_notified = False
    w_interval = 10
    w_backoff = 60

    # Logs view state
    log_ref: str = ""
    log_filename: str | None = None
    log_lines: list[str] = []
    log_offset = 0
    log_note: str | None = None
    log_needs_fetch = False

    # Quota view state
    quota_data: dict | None = None
    quota_note: str | None = None
    quota_needs_fetch = False

    # Submissions view state
    subs_data: list | None = None
    subs_note: str | None = None
    subs_needs_fetch = False

    def _enter_watch(ref: str, reset_started_now: bool = False) -> None:
        nonlocal view, prev_view, w_ref, w_watch_start, w_run_started_at
        nonlocal w_last_status, w_failure_msg, w_note, w_last_checked
        nonlocal w_history, w_next_poll, w_notified
        prev_view = "dash"
        view = "watch"
        w_ref = ref
        w_watch_start = time.monotonic()
        w_run_started_at = datetime.now(timezone.utc) if reset_started_now else None
        w_last_status = "QUEUED" if reset_started_now else None
        w_failure_msg = None
        w_note = "Restarted kernel" if reset_started_now else None
        w_last_checked = None
        w_history = [(datetime.now().astimezone(), "QUEUED")] if reset_started_now else []
        w_next_poll = time.monotonic() + (2.0 if reset_started_now else 0.0)
        w_notified = False

    def _enter_logs(ref: str, back_to: str) -> None:
        nonlocal view, prev_view, log_ref, log_filename, log_lines, log_offset, log_note, log_needs_fetch
        prev_view = back_to
        view = "logs"
        log_ref = ref
        log_filename = None
        log_lines = []
        log_offset = 0
        log_note = f"Fetching logs for {ref}..."
        log_needs_fetch = True

    def _enter_quota() -> None:
        nonlocal view, prev_view, quota_note, quota_needs_fetch
        prev_view = "dash"
        view = "quota"
        quota_note = "Fetching accelerator quota..."
        quota_needs_fetch = True

    def _enter_subs() -> None:
        nonlocal view, prev_view, subs_note, subs_needs_fetch
        prev_view = "dash"
        view = "subs"
        subs_note = f"Fetching submissions for {local_comp}..." if local_comp else "No local competition detected in kernel-metadata.json"
        subs_needs_fetch = bool(local_comp)

    def _selected_kernel() -> KernelInfo | None:
        if kernels and 0 <= selected_idx < len(kernels):
            return kernels[selected_idx]
        return None

    def _selected_ref() -> str | None:
        sel = _selected_kernel()
        if sel is not None:
            return sel.ref
        return local_ref

    def _render_dash(next_in: float) -> object:
        return render_dashboard(
            kernels=kernels,
            local_ref=local_ref,
            last_updated=dash_last_updated,
            next_refresh_in=next_in,
            live_mode=True,
            status_note=dash_note,
            selected_idx=selected_idx,
            project_mode=project_mode,
        )

    try:
        with raw_terminal_if_tty() as is_tty:
            with Live(console=console, auto_refresh=False, screen=is_tty) as live:
                dirty = True
                last_sec_drawn = -1
                while True:
                    now_mono = time.monotonic()
                    cur_sec = int(now_mono)
                    if cur_sec != last_sec_drawn and view in ("dash", "watch"):
                        last_sec_drawn = cur_sec
                        dirty = True

                    # ---------------- DASHBOARD VIEW ----------------
                    if view == "dash":
                        if now_mono >= dash_next_poll:
                            dash_note = "Refreshing..."
                            live.update(_render_dash(0), refresh=True)
                            try:
                                local_kernels = detect_local_kernels()
                                local_ref = local_kernels[0].ref if local_kernels else None
                                if not local_comp:
                                    local_comp = resolve_competition(None)
                                project_mode = (not show_all) and bool(local_kernels)
                                if project_mode:
                                    kernels, was_429 = fetch_local_kernels_with_status(
                                        local_kernels=local_kernels,
                                        search=search,
                                        cached=kernel_cache,
                                        force_all=dash_force_refresh,
                                    )
                                else:
                                    kernels, was_429 = fetch_kernels_with_status(
                                        limit=limit,
                                        search=search,
                                        cached=kernel_cache,
                                        force_all=dash_force_refresh,
                                    )
                                dash_force_refresh = False
                                for k in kernels:
                                    kernel_cache[k.ref] = k
                                dash_last_updated = datetime.now().astimezone()
                                if kernels:
                                    selected_idx = min(selected_idx, len(kernels) - 1)
                                else:
                                    selected_idx = 0
                                if was_429:
                                    dash_note = f"Kaggle rate limit (429) — backing off {dash_backoff}s"
                                    dash_next_poll = time.monotonic() + dash_backoff
                                    dash_backoff = min(300, dash_backoff * 2)
                                else:
                                    dash_note = None
                                    dash_backoff = 60
                                    dash_next_poll = time.monotonic() + interval
                            except RateLimitError:
                                dash_force_refresh = False
                                dash_note = f"Kaggle rate limit (429) — backing off {dash_backoff}s"
                                dash_next_poll = time.monotonic() + dash_backoff
                                dash_backoff = min(300, dash_backoff * 2)
                            except Exception as exc:
                                dash_force_refresh = False
                                dash_note = f"API error: {exc}"
                                dash_next_poll = time.monotonic() + interval
                            dirty = True

                        remaining = max(0.0, dash_next_poll - time.monotonic())
                        if dirty:
                            live.update(_render_dash(remaining), refresh=True)
                            dirty = False

                        key = read_key_nonblocking(0.15) if is_tty else None
                        if not is_tty:
                            time.sleep(0.25)
                        if not key:
                            continue
                        dirty = True

                        if key in ("q", "Q", "\x03"):
                            break
                        elif key in ("UP", "k"):
                            if kernels:
                                selected_idx = (selected_idx - 1) % len(kernels)
                                dash_note = None
                        elif key in ("DOWN", "j"):
                            if kernels:
                                selected_idx = (selected_idx + 1) % len(kernels)
                                dash_note = None
                        elif key == "ENTER":
                            sel = _selected_kernel()
                            if sel is not None and sel.status == "NOT_PUSHED":
                                dash_note = f"{sel.ref} is not pushed yet — press [P] to push"
                            else:
                                target = _selected_ref()
                                if target:
                                    _enter_watch(target)
                        elif key.isdigit() and key != "0":
                            idx = int(key) - 1
                            if 0 <= idx < len(kernels):
                                selected_idx = idx
                                if kernels[idx].status == "NOT_PUSHED":
                                    dash_note = f"{kernels[idx].ref} is not pushed yet — press [P] to push"
                                else:
                                    _enter_watch(kernels[idx].ref)
                        elif key == "r":
                            dash_force_refresh = True
                            dash_next_poll = 0.0
                        elif key == "u":
                            _enter_quota()
                        elif key == "s":
                            _enter_subs()
                        elif key == "l":
                            sel = _selected_kernel()
                            if sel is not None and sel.status == "NOT_PUSHED":
                                dash_note = f"{sel.ref} is not pushed yet — press [P] to push"
                            else:
                                target = _selected_ref()
                                if target:
                                    _enter_logs(target, back_to="dash")
                        elif key == "p":
                            sel = _selected_kernel()
                            if sel is not None and sel.status == "NOT_PUSHED":
                                dash_note = f"{sel.ref} is not pushed yet — press [P] to push"
                            else:
                                target = _selected_ref()
                                if target:
                                    dest_dir = default_output_dir(target)
                                    dash_note = f"Downloading outputs for {target} → {dest_dir}/..."
                                    live.update(_render_dash(remaining), refresh=True)
                                    try:
                                        files = download_output(target, dest_dir, force=True)
                                        dash_note = f"Downloaded {len(files)} file(s) from {target} to {dest_dir}/"
                                    except Exception as exc:
                                        dash_note = f"Pull failed: {exc}"
                        elif key == "R":
                            target = _selected_ref()
                            if target:
                                dash_note = f"Restarting {target}..."
                                live.update(_render_dash(remaining), refresh=True)
                                try:
                                    ref, _, _ = restart_kernel(target, sync_parent_code=True)
                                    kernel_cache.pop(ref, None)
                                    _enter_watch(ref, reset_started_now=True)
                                except Exception as exc:
                                    dash_note = f"Restart error: {exc}"
                        elif key == "P":
                            sel = _selected_kernel()
                            folder: Path | None = None
                            if sel is not None:
                                if sel.local_folder is not None:
                                    folder = sel.local_folder
                                else:
                                    matched = find_local_kernel_by_ref(sel.ref)
                                    if matched is not None:
                                        folder = matched.folder
                            else:
                                found = detect_local_metadata()
                                if found:
                                    _, folder = found

                            if folder is None:
                                dash_note = (
                                    f"No local folder found for {sel.ref}"
                                    if sel is not None
                                    else "No local kernel-metadata.json found to push"
                                )
                            else:
                                dash_note = f"Pushing local kernel from {folder.name}..."
                                live.update(_render_dash(remaining), refresh=True)
                                try:
                                    ref, _ = push_kernel(folder, sync_parent_code=True)
                                    kernel_cache.pop(ref, None)
                                    _enter_watch(ref, reset_started_now=True)
                                except Exception as exc:
                                    dash_note = f"Push error: {exc}"
                        elif key in ("o", "O"):
                            target = _selected_ref()
                            if target:
                                open_in_browser(f"https://www.kaggle.com/code/{target}")
                                dash_note = f"Opened {target} in browser"

                    # ---------------- WATCH VIEW ----------------
                    elif view == "watch":
                        if now_mono >= w_next_poll:
                            try:
                                st = fetch_kernel_status(w_ref)
                                w_last_checked = st.fetched_at
                                w_failure_msg = st.failure_message
                                w_backoff = 60
                                if w_note and w_note.startswith("Rate limited"):
                                    w_note = None
                                if st.status != w_last_status:
                                    prev_st = w_last_status
                                    w_last_status = st.status
                                    w_history.append((st.fetched_at, st.status))
                                    if prev_st is not None or w_run_started_at is None:
                                        updated_start = fetch_kernel_last_run_time(w_ref)
                                        if updated_start is not None:
                                            w_run_started_at = updated_start
                                        elif w_run_started_at is None:
                                            w_run_started_at = datetime.now(timezone.utc)
                                    # Notify when transitioning from active to terminal
                                    if prev_st in ACTIVE_STATUSES and st.status in TERMINAL_STATUSES and not w_notified:
                                        w_notified = True
                                        if st.status == "COMPLETE":
                                            send_notification("Kaggle Run Complete", f"{w_ref} finished successfully")
                                        elif st.status == "ERROR":
                                            send_notification("Kaggle Run Failed", f"{w_ref}: {(w_failure_msg or 'error')[:120]}")
                                w_next_poll = time.monotonic() + w_interval
                            except RateLimitError:
                                w_note = f"Rate limited (429) — retrying in {w_backoff}s"
                                w_next_poll = time.monotonic() + w_backoff
                                w_backoff = min(300, w_backoff * 2)
                            except Exception as exc:
                                w_failure_msg = f"Poll error: {exc}"
                                w_next_poll = time.monotonic() + w_interval
                            dirty = True

                        cur_status = w_last_status or "UNKNOWN"
                        run_elapsed: float | None = None
                        if w_run_started_at is not None and cur_status in ACTIVE_STATUSES:
                            run_elapsed = max(
                                0.0, (datetime.now(timezone.utc) - w_run_started_at).total_seconds()
                            )
                        if dirty:
                            live.update(
                                render_watch_panel(
                                    ref=w_ref,
                                    status=cur_status,
                                    failure_msg=w_failure_msg,
                                    run_elapsed_sec=run_elapsed,
                                    run_started_at=w_run_started_at if cur_status in ACTIVE_STATUSES else None,
                                    watch_elapsed_sec=time.monotonic() - w_watch_start,
                                    history=w_history,
                                    interval=w_interval,
                                    auto_download_dir=None,
                                    notify=True,
                                    last_checked=w_last_checked,
                                    from_menu=True,
                                    status_note=w_note,
                                ),
                                refresh=True,
                            )
                            dirty = False

                        key = read_key_nonblocking(0.15) if is_tty else None
                        if not key:
                            continue
                        dirty = True
                        if key in ("q", "Q", "\x03"):
                            break
                        elif key in ("b", "B", "ESC", "BACKSPACE"):
                            view = "dash"
                            dash_next_poll = 0.0
                        elif key == "r":
                            w_next_poll = 0.0
                            w_note = None
                        elif key == "l":
                            _enter_logs(w_ref, back_to="watch")
                        elif key == "p":
                            dest_dir = default_output_dir(w_ref)
                            w_note = f"Downloading outputs to {dest_dir}/..."
                            try:
                                files = download_output(w_ref, dest_dir, force=True)
                                w_note = f"Downloaded {len(files)} file(s) to {dest_dir}/"
                            except Exception as exc:
                                w_note = f"Pull failed: {exc}"
                        elif key in ("o", "O"):
                            open_in_browser(f"https://www.kaggle.com/code/{w_ref}")
                            w_note = "Opened in browser"
                        elif key == "R":
                            try:
                                restart_kernel(w_ref, sync_parent_code=True)
                                _enter_watch(w_ref, reset_started_now=True)
                            except Exception as exc:
                                w_failure_msg = f"Restart failed: {exc}"

                    # ---------------- LOGS VIEW ----------------
                    elif view == "logs":
                        page_size = max(10, console.size.height - 8)
                        if log_needs_fetch:
                            live.update(
                                render_logs_panel(log_ref, log_filename, log_lines, log_offset, page_size, log_note),
                                refresh=True,
                            )
                            try:
                                fname, content = fetch_log_text(log_ref)
                                log_filename = fname
                                log_lines = content.splitlines() if content else []
                                log_offset = max(0, len(log_lines) - page_size)
                                log_note = None if fname else "No .log file available yet."
                            except Exception as exc:
                                log_note = f"Failed to fetch logs: {exc}"
                            log_needs_fetch = False
                            dirty = True

                        if dirty:
                            live.update(
                                render_logs_panel(log_ref, log_filename, log_lines, log_offset, page_size, log_note),
                                refresh=True,
                            )
                            dirty = False

                        key = read_key_nonblocking(0.15) if is_tty else None
                        if not key:
                            continue
                        dirty = True
                        max_off = max(0, len(log_lines) - page_size)
                        if key in ("q", "Q", "\x03"):
                            break
                        elif key in ("b", "B", "ESC", "BACKSPACE"):
                            view = prev_view
                        elif key in ("UP", "k"):
                            log_offset = max(0, log_offset - 1)
                        elif key in ("DOWN", "j"):
                            log_offset = min(max_off, log_offset + 1)
                        elif key == "PGUP":
                            log_offset = max(0, log_offset - page_size)
                        elif key in ("PGDN", " "):
                            log_offset = min(max_off, log_offset + page_size)
                        elif key == "g":
                            log_offset = 0
                        elif key == "G":
                            log_offset = max_off
                        elif key == "r":
                            log_note = "Refreshing logs..."
                            log_needs_fetch = True

                    # ---------------- QUOTA VIEW ----------------
                    elif view == "quota":
                        if quota_needs_fetch:
                            live.update(
                                render_subview(
                                    render_quota_table(quota_data) if quota_data else Text("Loading...", style="cyan"),
                                    status_note=quota_note,
                                ),
                                refresh=True,
                            )
                            try:
                                quota_data = fetch_quota()
                                quota_note = None
                            except Exception as exc:
                                quota_note = f"Quota error: {exc}"
                            quota_needs_fetch = False
                            dirty = True

                        if dirty:
                            live.update(
                                render_subview(
                                    render_quota_table(quota_data) if quota_data else Text("Unavailable", style="red"),
                                    status_note=quota_note,
                                ),
                                refresh=True,
                            )
                            dirty = False

                        key = read_key_nonblocking(0.15) if is_tty else None
                        if not key:
                            continue
                        dirty = True
                        if key in ("q", "Q", "\x03"):
                            break
                        elif key in ("b", "B", "ESC", "BACKSPACE"):
                            view = "dash"
                        elif key == "r":
                            quota_note = "Refreshing quota..."
                            quota_needs_fetch = True

                    # ---------------- SUBMISSIONS VIEW ----------------
                    elif view == "subs":
                        if subs_needs_fetch and local_comp:
                            live.update(
                                render_subview(
                                    render_submissions_table(local_comp, subs_data or []),
                                    status_note=subs_note,
                                ),
                                refresh=True,
                            )
                            try:
                                subs_data = fetch_submissions(local_comp)
                                subs_note = None
                            except Exception as exc:
                                subs_note = f"Submissions error: {exc}"
                            subs_needs_fetch = False
                            dirty = True

                        if dirty:
                            content = (
                                render_submissions_table(local_comp, subs_data or [])
                                if local_comp
                                else Panel(
                                    Text("No competition found in local kernel-metadata.json.\nUse: kmon subs <competition-slug>", style="yellow"),
                                    title="Submissions",
                                    box=box.ROUNDED,
                                )
                            )
                            live.update(render_subview(content, status_note=subs_note), refresh=True)
                            dirty = False

                        key = read_key_nonblocking(0.15) if is_tty else None
                        if not key:
                            continue
                        dirty = True
                        if key in ("q", "Q", "\x03"):
                            break
                        elif key in ("b", "B", "ESC", "BACKSPACE"):
                            view = "dash"
                        elif key == "r" and local_comp:
                            subs_note = "Refreshing submissions..."
                            subs_needs_fetch = True

    except KeyboardInterrupt:
        return


def _run_dashboard(
    limit: int,
    interval: int,
    once: bool,
    search: str | None,
    show_all: bool = False,
) -> None:
    if once:
        local_kernels = detect_local_kernels()
        local_ref = local_kernels[0].ref if local_kernels else None
        project_mode = (not show_all) and bool(local_kernels)
        msg = (
            "[cyan]Fetching local project kernel statuses...[/]"
            if project_mode
            else "[cyan]Fetching Kaggle kernels & statuses...[/]"
        )
        with console.status(msg):
            if project_mode:
                kernels, was_429 = fetch_local_kernels_with_status(
                    local_kernels=local_kernels, search=search
                )
            else:
                kernels, was_429 = fetch_kernels_with_status(limit=limit, search=search)
        console.print(
            render_dashboard(
                kernels=kernels,
                local_ref=local_ref,
                last_updated=datetime.now().astimezone(),
                live_mode=False,
                status_note="Some statuses skipped due to Kaggle rate limit (429)." if was_429 else None,
                project_mode=project_mode,
            )
        )
        return
    _run_interactive_tui(limit=limit, interval=interval, search=search, show_all=show_all)


@click.group(invoke_without_command=True)
@click.version_option(__version__, prog_name="kmon")
@click.option("-n", "--limit", default=10, show_default=True, help="Number of recent kernels to display.")
@click.option("-i", "--interval", default=30, show_default=True, help="Refresh interval in seconds.")
@click.option("--once", is_flag=True, help="Print status table once and exit.")
@click.option("-s", "--search", default=None, help="Filter kernels by search string.")
@click.option("-a", "--all", "show_all", is_flag=True, help="Show all Kaggle kernels instead of only local project kernels.")
@click.pass_context
def main(
    ctx: click.Context,
    limit: int,
    interval: int,
    once: bool,
    search: str | None,
    show_all: bool,
) -> None:
    """kmon — Interactive console monitor for Kaggle kernels & submissions."""
    if ctx.invoked_subcommand is None:
        _run_dashboard(limit=limit, interval=interval, once=once, search=search, show_all=show_all)


@main.command("dash")
@click.option("-n", "--limit", default=10, show_default=True, help="Number of recent kernels to display.")
@click.option("-i", "--interval", default=30, show_default=True, help="Refresh interval in seconds.")
@click.option("--once", is_flag=True, help="Print status table once and exit.")
@click.option("-s", "--search", default=None, help="Filter kernels by search string.")
@click.option("-a", "--all", "show_all", is_flag=True, help="Show all Kaggle kernels instead of only local project kernels.")
def dash_cmd(
    limit: int,
    interval: int,
    once: bool,
    search: str | None,
    show_all: bool,
) -> None:
    """Live interactive dashboard of your Kaggle kernels & tools."""
    _run_dashboard(limit=limit, interval=interval, once=once, search=search, show_all=show_all)


@main.command("ls")
@click.option("-n", "--limit", default=15, show_default=True, help="Number of recent kernels to display.")
@click.option("-s", "--search", default=None, help="Filter kernels by search string.")
@click.option("-a", "--all", "show_all", is_flag=True, help="Show all Kaggle kernels instead of only local project kernels.")
def ls_cmd(limit: int, search: str | None, show_all: bool) -> None:
    """List your Kaggle kernels and their live statuses once."""
    _run_dashboard(limit=limit, interval=10, once=True, search=search, show_all=show_all)


@main.command("status")
@click.argument("kernel_ref", required=False)
def status_cmd(kernel_ref: str | None) -> None:
    """Check current status of a kernel (auto-detects local kernel-metadata.json)."""
    ref = _require_ref(kernel_ref)
    st = fetch_kernel_status(ref)
    line = Text()
    line.append(ref, style="bold white")
    line.append("  ")
    line.append_text(format_status(st.status))
    if st.status in ACTIVE_STATUSES:
        started = fetch_kernel_last_run_time(ref)
        if started is not None:
            elapsed = max(0.0, (datetime.now(timezone.utc) - started).total_seconds())
            verb = "running for" if st.status == "RUNNING" else "queued for"
            line.append(f"  ({verb} {format_duration(elapsed)})", style="dim")
    console.print(line)
    if st.failure_message:
        console.print(f"[bold red]Error:[/] {st.failure_message}")


@main.command("watch")
@click.argument("kernel_ref", required=False)
@click.option("-i", "--interval", default=10, show_default=True, help="Poll interval in seconds.")
@click.option(
    "-d",
    "--download",
    is_flag=True,
    help="Automatically download outputs when the run finishes.",
)
@click.option(
    "-o",
    "--out",
    "out_dir",
    default=None,
    help="Destination directory for --download (default: kaggle_out/<kernel-slug>).",
)
@click.option("--notify/--no-notify", default=True, show_default=True, help="Send macOS notification on finish.")
def watch_cmd(
    kernel_ref: str | None,
    interval: int,
    download: bool,
    out_dir: str | None,
    notify: bool,
) -> None:
    """Watch a single kernel run live until completion."""
    ref = _require_ref(kernel_ref)
    dl_dir = (Path(out_dir) if out_dir else default_output_dir(ref)) if download else None
    code = _run_watch_standalone(ref=ref, interval=interval, download_dir=dl_dir, notify=notify)
    raise SystemExit(code)


@main.command("logs")
@click.argument("kernel_ref", required=False)
@click.option("-t", "--tail", default=80, show_default=True, help="Number of last lines to show (0 for all).")
@click.option("--raw", is_flag=True, help="Print raw log text without formatting.")
def logs_cmd(kernel_ref: str | None, tail: int, raw: bool) -> None:
    """Fetch and display the execution .log of a Kaggle kernel."""
    ref = _require_ref(kernel_ref)
    with console.status(f"[cyan]Fetching logs for {ref}...[/]"):
        filename, content = fetch_log_text(ref)

    if not filename:
        console.print(f"[yellow]No .log file available yet for {ref}.[/]")
        raise SystemExit(1)

    lines = content.splitlines()
    if tail > 0 and len(lines) > tail:
        omitted = len(lines) - tail
        lines = lines[-tail:]
    else:
        omitted = 0

    if raw:
        for ln in lines:
            click.echo(ln)
        return

    rendered = Text()
    if omitted > 0:
        rendered.append(f"... ({omitted} earlier lines omitted; use --tail 0 for full log)\n", style="dim")
    for ln in lines:
        low = ln.lower()
        if any(tok in low for tok in ("traceback", "error:", "exception", "fatal", "killed")):
            rendered.append(ln + "\n", style="bold red")
        elif "warning" in low:
            rendered.append(ln + "\n", style="yellow")
        else:
            rendered.append(ln + "\n")

    console.print(Panel(rendered, title=f"[bold]{ref}[/] · [cyan]{filename}[/]", box=box.ROUNDED))


@main.command("pull")
@click.argument("kernel_ref", required=False)
@click.option("-o", "--out", "out_dir", default=None, help="Output directory (default: kaggle_out/<kernel-slug>).")
def pull_cmd(kernel_ref: str | None, out_dir: str | None) -> None:
    """Download output files from a Kaggle kernel."""
    ref = _require_ref(kernel_ref)
    dest = Path(out_dir) if out_dir else default_output_dir(ref)
    with console.status(f"[cyan]Downloading outputs for {ref} → {dest}...[/]"):
        files = download_output(ref, dest, force=True)
    console.print(f"[bold green]Downloaded[/] outputs for [bold]{ref}[/] to [cyan]{dest}[/]:")
    _print_downloaded_files(files, dest)


@main.command("push")
@click.argument("folder", required=False)
@click.option("-w", "--watch", "do_watch", is_flag=True, help="Watch kernel run immediately after push.")
@click.option("-d", "--download", is_flag=True, help="Auto-download output when watch finishes (implies -w).")
@click.option("-o", "--out", "out_dir", default=None, help="Output directory for -d (default: kaggle_out/<kernel-slug>).")
@click.option("-i", "--interval", default=5, show_default=True, help="Watch poll interval in seconds.")
@click.option("--sync/--no-sync", default=True, show_default=True, help="Sync newer code_file from parent dir.")
def push_cmd(
    folder: str | None,
    do_watch: bool,
    download: bool,
    out_dir: str | None,
    interval: int,
    sync: bool,
) -> None:
    """Push a local kernel to Kaggle (and optionally watch it live)."""
    if folder:
        target_dir = Path(folder)
    else:
        found = detect_local_metadata()
        if not found:
            console.print("[bold red]Error:[/] kernel-metadata.json not found in current directory or subdirectories")
            raise SystemExit(1)
        _, target_dir = found

    with console.status(f"[cyan]Pushing kernel from {target_dir}...[/]"):
        try:
            ref, url = push_kernel(target_dir, sync_parent_code=sync)
        except Exception as exc:
            console.print(f"[bold red]Kernel push error:[/] {exc}")
            raise SystemExit(1)

    console.print(f"[bold green]Pushed[/] [bold]{ref}[/]")
    if url:
        console.print(f"URL: [underline cyan]{url}[/]")

    if do_watch or download:
        console.print()
        dl_dir = (Path(out_dir) if out_dir else default_output_dir(ref)) if download else None
        code = _run_watch_standalone(ref=ref, interval=interval, download_dir=dl_dir, notify=True)
        raise SystemExit(code)


@main.command("restart")
@click.argument("kernel_ref", required=False)
@click.option("--watch/--no-watch", "do_watch", default=True, show_default=True, help="Watch run immediately after restart.")
@click.option("-d", "--download", is_flag=True, help="Auto-download outputs when finished (implies --watch).")
@click.option("-o", "--out", "out_dir", default=None, help="Output directory for -d (default: kaggle_out/<kernel-slug>).")
@click.option("-i", "--interval", default=5, show_default=True, help="Watch poll interval in seconds.")
@click.option("--sync/--no-sync", default=True, show_default=True, help="Sync newer local code_file before push.")
def restart_cmd(
    kernel_ref: str | None,
    do_watch: bool,
    download: bool,
    out_dir: str | None,
    interval: int,
    sync: bool,
) -> None:
    """Restart a Kaggle kernel (re-pushes local files or pull+push remote)."""
    target = kernel_ref or resolve_kernel_ref(None)
    if not target:
        _require_ref(None)
    with console.status(f"[cyan]Restarting {target}...[/]"):
        try:
            ref, url, mode = restart_kernel(target, sync_parent_code=sync)
        except Exception as exc:
            console.print(f"[bold red]Kernel restart error:[/] {exc}")
            raise SystemExit(1)

    console.print(f"[bold green]Restarted[/] [bold]{ref}[/] [dim]({mode})[/]")
    if url:
        console.print(f"URL: [underline cyan]{url}[/]")

    if do_watch or download:
        console.print()
        dl_dir = (Path(out_dir) if out_dir else default_output_dir(ref)) if download else None
        code = _run_watch_standalone(ref=ref, interval=interval, download_dir=dl_dir, notify=True)
        raise SystemExit(code)


@main.command("subs")
@click.argument("competition", required=False)
@click.option("-w", "--watch", "do_watch", is_flag=True, help="Watch until pending submissions finish scoring.")
@click.option("-i", "--interval", default=10, show_default=True, help="Poll interval in seconds.")
def subs_cmd(competition: str | None, do_watch: bool, interval: int) -> None:
    """Show competition submissions & scores (auto-detects from kernel-metadata.json)."""
    comp = resolve_competition(competition)
    if not comp:
        console.print(
            "[bold red]Error:[/] Could not determine competition.\n"
            "Pass it explicitly (e.g. [cyan]kmon subs bhw-1-dl-2026-2027[/])."
        )
        raise SystemExit(1)

    if not do_watch:
        with console.status(f"[cyan]Fetching submissions for {comp}...[/]"):
            subs = fetch_submissions(comp)
        console.print(render_submissions_table(comp, subs))
        return

    try:
        with Live(console=console, refresh_per_second=2) as live:
            while True:
                subs = fetch_submissions(comp)
                live.update(render_submissions_table(comp, subs))
                has_pending = any(s.status in ACTIVE_STATUSES or s.status == "PENDING" for s in subs)
                if not has_pending:
                    if subs:
                        top = subs[0]
                        send_notification(
                            f"Kaggle Submission ({comp})",
                            f"{top.file_name}: {top.status} | public={top.public_score}",
                        )
                    break
                time.sleep(interval)
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped watching submissions.[/]")


@main.command("quota")
def quota_cmd() -> None:
    """Show your Kaggle GPU & TPU accelerator quota."""
    with console.status("[cyan]Fetching Kaggle accelerator quota...[/]"):
        q = fetch_quota()
    console.print(render_quota_table(q))


@main.command("open")
@click.argument("kernel_ref", required=False)
def open_cmd(kernel_ref: str | None) -> None:
    """Open the Kaggle kernel page in your default browser."""
    ref = _require_ref(kernel_ref)
    url = f"https://www.kaggle.com/code/{ref}"
    open_in_browser(url)
    console.print(f"Opened [underline cyan]{url}[/]")


if __name__ == "__main__":
    main()
