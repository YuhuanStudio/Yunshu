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
