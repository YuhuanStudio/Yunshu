"""What one sandboxed tool call returns, and the text the model reads for it."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ExecResult:
    ok: bool = True
    error_code: str | None = None  # Anthropic error_code vocabulary
    stdout: str = ""
    stderr: str = ""
    return_code: int = 0
    files: list[dict] = field(default_factory=list)  # [{"file_id", "filename"}]
    refused: list[dict] = field(
        default_factory=list
        # output files the Files store did not take: [{"filename", "bytes", "reason", "needed_bytes"}]
    )
    data: dict = field(default_factory=dict)  # text-editor result fields
    text: str = ""  # what the model reads
    elapsed: float = 0.0
    notes: list[str] = field(default_factory=list)
    calls: list[dict] = field(
        default_factory=list
    )  # python: tool calls the cell is waiting on
    changed: list = field(
        default_factory=list
    )  # python: files created or modified (files.Entry)
    state_lost: bool = (
        False  # python: the process was replaced, earlier variables are gone
    )


def clip(b: bytes, truncated: bool) -> str:
    s = b.decode("utf-8", errors="replace")
    return s + ("\n[output truncated]" if truncated else "")


def note_refused(r: ExecResult, refused: list[dict]) -> None:
    """A refused output file never vanishes: it is listed in the result (the model and the client read stderr), and
    counted as a fallback."""
    if not refused:
        return
    from yunshu_engine import fallbacks

    r.refused = refused
    for f in refused:
        need = (
            f" ({f['needed_bytes'] / (1 << 20):.0f} MiB more free space needed)"
            if f.get("needed_bytes")
            else ""
        )
        line = f"[yunshu] output file {f['filename']} ({f['bytes']} bytes) was NOT saved: {f['reason']}{need}"
        r.stderr = (
            r.stderr
            + ("" if r.stderr.endswith("\n") or not r.stderr else "\n")
            + line
            + "\n"
        )
        fallbacks.record(
            "code_exec_output_refused", lambda f=f: f"{f['filename']}: {f['reason']}"
        )


def model_text(r: ExecResult) -> str:
    if not r.ok:
        return f"Error: {r.error_code}" + (f" ({r.text})" if r.text else "")
    parts = [f"exit code: {r.return_code}"]
    if r.state_lost:
        parts.append(
            "note: the Python process was restarted; variables from earlier calls are gone"
        )
    if r.stdout:
        parts.append("stdout:\n" + r.stdout)
    if r.stderr:
        parts.append("stderr:\n" + r.stderr)
    if r.files:
        parts.append("files saved: " + ", ".join(f["filename"] for f in r.files))
    return "\n".join(parts)
