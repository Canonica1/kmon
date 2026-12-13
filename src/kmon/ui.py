from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from rich import box
from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from .kaggle_client import ACTIVE_STATUSES, KernelInfo, SubmissionInfo

STATUS_STYLES: dict[str, tuple[str, str]] = {
    "RUNNING": ("● RUNNING", "bold cyan"),
    "QUEUED": ("◷ QUEUED", "bold yellow"),
    "COMPLETE": ("✓ COMPLETE", "bold green"),
    "ERROR": ("✗ ERROR", "bold red"),
    "CANCEL_REQUESTED": ("⊘ CANCELLING", "bold magenta"),
    "CANCEL_ACKNOWLEDGED": ("⊘ CANCELLED", "bold magenta"),
    "CANCELLED": ("⊘ CANCELLED", "bold magenta"),
    "PENDING": ("◷ PENDING", "bold yellow"),
    "NOT_PUSHED": ("○ NOT PUSHED", "dim"),
    "NO_RUN": ("○ NO RUN", "dim"),
    "UNKNOWN": ("⏳ WAIT", "yellow"),
}


def format_status(status: str) -> Text:
    label, style = STATUS_STYLES.get(status.upper(), (f"? {status}", "dim"))
    return Text(label, style=style)


def format_duration(seconds: float) -> str:
    sec = max(0, int(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def format_relative_time(dt: datetime | None) -> str:
    if dt is None:
        return "—"
    now = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local_dt = dt.astimezone()
    diff = (now - dt).total_seconds()
    if diff < 0:
        rel = "now"
    elif diff < 60:
        rel = f"{int(diff)}s"
    elif diff < 3600:
        rel = f"{int(diff // 60)}m"
    elif diff < 86400:
        rel = f"{int(diff // 3600)}h"
    else:
        rel = f"{int(diff // 86400)}d"
    return f"{local_dt.strftime('%m-%d %H:%M')} ({rel})"


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def _format_local_folder(folder: Path | None, base: Path) -> str:
    if folder is None:
        return "—"
    try:
        rel = folder.resolve().relative_to(base)
        rel_str = str(rel)
        return "." if rel_str in ("", ".") else rel_str
    except ValueError:
        return folder.name


def render_dashboard(
    kernels: list[KernelInfo],
    local_ref: str | None = None,
    last_updated: datetime | None = None,
    next_refresh_in: float | None = None,
    live_mode: bool = True,
    status_note: str | None = None,
    selected_idx: int = 0,
    project_mode: bool = False,
    cwd: Path | None = None,
) -> RenderableType:
    base = (cwd or Path.cwd()).resolve()
    header = Table.grid(expand=True)
    header.add_column(justify="left")
    header.add_column(justify="right")

    title_text = Text("kmon", style="bold cyan")
    title_text.append(" · Kaggle Kernel Monitor", style="bold white")
    if project_mode:
        title_text.append("  |  project: ", style="dim")
        title_text.append(base.name, style="bold green")
    elif local_ref:
        title_text.append("  |  local: ", style="dim")
        title_text.append(local_ref, style="bold green")

    right_text = Text()
    if last_updated:
        right_text.append(f"updated {last_updated.strftime('%H:%M:%S')}", style="dim")
    if live_mode and next_refresh_in is not None:
        right_text.append(f"  (next in {max(0, int(next_refresh_in))}s)", style="dim cyan")
    header.add_row(title_text, right_text)

    has_folders = project_mode or any(k.local_folder is not None for k in kernels)
    has_details = any(k.failure_message for k in kernels)
    table = Table(
        box=box.ROUNDED,
        expand=True,
        header_style="bold cyan",
        border_style="dim white",
        show_lines=False,
    )
    table.add_column("#", style="dim", width=4, justify="right", no_wrap=True)
    if has_folders:
        table.add_column("Folder", min_width=14, ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column("Kernel", ratio=3, no_wrap=True, overflow="ellipsis")
    table.add_column("Status", width=14, no_wrap=True)
    table.add_column("Last Run", width=18, no_wrap=True)
    if has_details:
        table.add_column("Details", ratio=2, overflow="fold")

    if not kernels:
        row: list[RenderableType] = ["—"]
        if has_folders:
            row.append("—")
        row.extend(["[dim]No kernels found[/]", "—", "—"])
        if has_details:
            row.append("—")
        table.add_row(*row)
    else:
        for idx, k in enumerate(kernels, start=1):
            is_selected = live_mode and (idx - 1 == selected_idx)
            is_local = k.local_folder is not None or (local_ref is not None and k.ref == local_ref)

            num_cell = Text(
                f"▸ {idx}" if is_selected else f"  {idx}",
                style="bold cyan" if is_selected else "dim",
            )

            ref_text = Text()
            if is_local and not project_mode:
                ref_text.append("★ ", style="bold green")
            ref_text.append(
                k.ref,
                style="bold cyan" if is_selected else ("bold white" if is_local else "white"),
            )

            row_cells: list[RenderableType] = [num_cell]
            if has_folders:
                folder_label = _format_local_folder(k.local_folder, base)
                row_cells.append(
                    Text(
                        folder_label,
                        style="bold cyan" if is_selected else ("green" if k.local_folder else "dim"),
                    )
                )
            row_cells.extend(
                [
                    ref_text,
                    format_status(k.status),
                    format_relative_time(k.last_run_time),
                ]
            )
            if has_details:
                row_cells.append(Text(k.failure_message or "", style="red" if k.failure_message else "dim"))
            table.add_row(*row_cells)

    items: list[RenderableType] = [header, table]
    if status_note:
        low_note = status_note.lower()
        note_style = "bold red" if ("error" in low_note or "failed" in low_note) else "yellow"
        items.append(Text(status_note, style=note_style))
    if live_mode:
        footer1 = Text()
        for key, label, style in (
            ("↑/↓", "select", "bold cyan"),
            ("Enter/1-9", "watch", "bold cyan"),
            ("l", "logs", "bold cyan"),
            ("p", "pull", "bold cyan"),
            ("R", "restart", "bold yellow"),
            ("P", "push", "bold yellow"),
        ):
            footer1.append(f"[{key}]", style=style)
            footer1.append(f" {label}  ", style="dim")

        footer2 = Text()
        for key, label, style in (
            ("u", "quota", "bold magenta"),
            ("s", "subs", "bold magenta"),
            ("o", "open", "bold cyan"),
            ("r", "refresh", "bold cyan"),
            ("q", "quit", "bold red"),
        ):
            footer2.append(f"[{key}]", style=style)
            footer2.append(f" {label}  ", style="dim")

        items.append(footer1)
        items.append(footer2)

    return Group(*items)


def render_watch_panel(
    ref: str,
    status: str,
    failure_msg: str | None,
    run_elapsed_sec: float | None,
    run_started_at: datetime | None,
    watch_elapsed_sec: float,
    history: list[tuple[datetime, str]],
    interval: int,
    auto_download_dir: Path | None,
    notify: bool,
    last_checked: datetime | None,
    from_menu: bool = False,
    status_note: str | None = None,
) -> RenderableType:
    url = f"https://www.kaggle.com/code/{ref}"

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold dim", width=16)
    grid.add_column()

    grid.add_row("Kernel", Text(ref, style="bold white"))
    grid.add_row("URL", Text(url, style="underline cyan"))

    status_badge = format_status(status)
    if status in ACTIVE_STATUSES:
        status_cell: RenderableType = Spinner("dots", text=status_badge, style="cyan")
    else:
        status_cell = status_badge
    grid.add_row("Status", status_cell)

    if run_elapsed_sec is not None and run_started_at is not None:
        started_local = run_started_at.astimezone().strftime("%H:%M:%S")
        label = "Running for" if status == "RUNNING" else ("Queued for" if status == "QUEUED" else "Run time")
        grid.add_row(
            label,
            f"[bold white]{format_duration(run_elapsed_sec)}[/]  [dim](since {started_local} · watching {format_duration(watch_elapsed_sec)})[/]",
        )
    else:
        grid.add_row("Watching", format_duration(watch_elapsed_sec))

    if last_checked:
        grid.add_row("Last check", f"{last_checked.strftime('%H:%M:%S')}  (every {interval}s)")

    opts: list[str] = []
    if notify:
        opts.append("macOS notify")
    if auto_download_dir:
        opts.append(f"auto-download → {auto_download_dir}")
    if opts:
        grid.add_row("Options", ", ".join(opts))

    if failure_msg:
        grid.add_row("Error", Text(failure_msg, style="bold red"))

    if status_note:
        grid.add_row("Note", Text(status_note, style="yellow"))

    if history:
        hist_text = Text()
        for i, (ts, st) in enumerate(history):
            if i > 0:
                hist_text.append("\n")
            hist_text.append(f"{ts.strftime('%H:%M:%S')}  ", style="dim")
            hist_text.append_text(format_status(st))
        grid.add_row("Timeline", hist_text)

    border = "cyan" if status in ACTIVE_STATUSES else ("green" if status == "COMPLETE" else "red")
    if from_menu:
        subtitle = "[dim]b/Esc: back to menu · R: restart · l: logs · p: pull · o: open · q: quit[/]"
    else:
        subtitle = "[dim]R: restart · l: logs · p: pull · o: open · q / Ctrl+C: stop[/]"
    return Panel(
        grid,
        title="[bold]kmon watch[/]",
        subtitle=subtitle,
        border_style=border,
        box=box.ROUNDED,
        padding=(1, 2),
    )


def render_logs_panel(
    ref: str,
    filename: str | None,
    lines: list[str],
    offset: int,
    page_size: int,
    status_note: str | None = None,
) -> RenderableType:
    total = len(lines)
    if not filename or total == 0:
        body: RenderableType = Text(
            status_note or "No .log file available yet (logs appear after run finishes or flushes).",
            style="yellow",
        )
        title = f"[bold]{ref}[/] · [cyan]logs[/]"
    else:
        start = max(0, min(offset, max(0, total - 1)))
        end = min(total, start + page_size)
        rendered = Text()
        for ln in lines[start:end]:
            low = ln.lower()
            if any(tok in low for tok in ("traceback", "error:", "exception", "fatal", "killed")):
                rendered.append(ln + "\n", style="bold red")
            elif "warning" in low:
                rendered.append(ln + "\n", style="yellow")
            else:
                rendered.append(ln + "\n")
        body = rendered
        title = f"[bold]{ref}[/] · [cyan]{filename}[/]  [dim](lines {start + 1}-{end} of {total})[/]"

    items: list[RenderableType] = [
        Panel(
            body,
            title=title,
            subtitle="[dim]↑/↓/j/k: scroll · g/G: top/bottom · r: refresh · b/Esc: back · q: quit[/]",
            box=box.ROUNDED,
            border_style="cyan",
        )
    ]
    if status_note and filename:
        items.append(Text(status_note, style="yellow"))
    return Group(*items)


def render_subview(
    content: RenderableType,
    status_note: str | None = None,
    extra_keys: str = "",
) -> RenderableType:
    items: list[RenderableType] = [content]
    if status_note:
        items.append(Text(status_note, style="yellow"))
    footer = Text()
    footer.append("[b/Esc]", style="bold cyan")
    footer.append(" back to menu  ", style="dim")
    footer.append("[r]", style="bold cyan")
    footer.append(" refresh  ", style="dim")
    if extra_keys:
        footer.append(extra_keys + "  ", style="dim")
    footer.append("[q]", style="bold red")
    footer.append(" quit", style="dim")
    items.append(footer)
    return Group(*items)


def render_quota_table(quota: dict) -> RenderableType:
    table = Table(
        title="Kaggle Accelerator Quota",
        box=box.ROUNDED,
        header_style="bold white",
        border_style="bright_black",
    )
    table.add_column("Accelerator", style="bold cyan", width=12)
    table.add_column("Used", justify="right", width=14)
    table.add_column("Remaining", justify="right", style="bold green", width=14)
    table.add_column("Total", justify="right", width=14)
    table.add_column("Usage", width=18)

    for label, key in (("GPU", "gpu"), ("TPU", "tpu")):
        info = quota.get(key) or {}
        used = float(info.get("used", 0.0))
        total = float(info.get("total", 0.0))
        rem = max(0.0, total - used)
        pct = (used / total * 100.0) if total > 0 else 0.0
        bar_len = 10
        filled = min(bar_len, int(round(pct / 100.0 * bar_len)))
        bar_color = "red" if pct >= 90 else ("yellow" if pct >= 70 else "green")
        bar = f"[{bar_color}]{'█' * filled}[/][dim]{'░' * (bar_len - filled)}[/] {pct:4.0f}%"
        table.add_row(
            label,
            format_duration(used),
            format_duration(rem),
            format_duration(total),
            bar,
        )

    refresh_dt = quota.get("refresh_time")
    if refresh_dt is not None:
        local_dt = refresh_dt.astimezone()
        note = Text(f"Quota resets: {local_dt.strftime('%Y-%m-%d %H:%M %Z')}", style="dim")
        return Group(table, note)
    return table


def render_submissions_table(competition: str, subs: list[SubmissionInfo]) -> RenderableType:
    table = Table(
        title=f"Submissions · {competition}",
        box=box.ROUNDED,
        expand=True,
        header_style="bold white",
        border_style="bright_black",
    )
    table.add_column("Date", width=18, no_wrap=True)
    table.add_column("File", ratio=2, overflow="fold")
    table.add_column("Status", width=12, no_wrap=True)
    table.add_column("Public", width=10, justify="right")
    table.add_column("Private", width=10, justify="right")
    table.add_column("Description", ratio=2, overflow="fold")

    if not subs:
        table.add_row("—", "[dim]No submissions yet[/]", "—", "—", "—", "—")
    else:
        for s in subs:
            desc = s.description
            if s.error_description:
                desc = f"[red]{s.error_description}[/]" + (f" ({desc})" if desc else "")
            table.add_row(
                format_relative_time(s.date),
                s.file_name,
                format_status(s.status),
                s.public_score,
                s.private_score,
                desc,
            )
    return table
