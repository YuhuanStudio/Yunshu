"""The text editor tool (view / create / str_replace): runs in the gateway, confined to the container directory.

Every open goes through ``files.open_confined`` (descriptor walk, O_NOFOLLOW) so a link the sandbox swaps in cannot
lead out of the container."""

from __future__ import annotations

import base64
import contextlib
import os
import stat as stat_mod
from pathlib import Path

from . import files as cfiles
from .containers import Container, note_delta
from .result import ExecResult

MAX_EDITOR_READ_BYTES = (
    16 << 20
)  # the text editor never loads a larger file (view / str_replace / insert)
VIEW_LIMIT = 200_000  # characters handed back by one text-editor view


# ── text editor (runs in the gateway, confined to the container) ─────────
def resolve(c: Container, path: str | None) -> tuple[Path, list[str]] | None:
    """(container root, components below it), normalised lexically. The editor opens these
    with ``files.open_confined`` (descriptor walk, O_NOFOLLOW), never through a resolved
    path, so a link the sandbox swaps in between check and use cannot lead out."""
    if not isinstance(path, str) or not path or "\0" in path:
        return None
    roots = [c.path, c.path.resolve()]
    rel = None
    if path.startswith("/"):
        for r in roots:
            with contextlib.suppress(ValueError):
                rel = os.path.normpath(Path(path).relative_to(r))
                break
        if rel is None:
            rel = os.path.normpath("work/" + path.lstrip("/"))
    else:
        rel = os.path.normpath("work/" + path)
    if rel == ".":
        return roots[1], []
    parts = rel.split("/")
    if parts[0] == ".." or any(len(x.encode()) > cfiles.MAX_NAME for x in parts):
        return None
    return roots[1], parts


def read_fd(fd: int) -> bytes:
    chunks = []
    total = 0
    while b := os.read(fd, 1 << 20):
        chunks.append(b)
        total += len(b)
        if total > MAX_EDITOR_READ_BYTES:  # grew while being read
            break
    return b"".join(chunks)[: MAX_EDITOR_READ_BYTES + 1]


def replace_fd(fd: int, data: bytes, root: Path | None = None) -> ExecResult | None:
    """Overwrite the regular file behind ``fd`` (None on success); ``root`` is the container's directory."""
    st = os.fstat(fd)
    if not stat_mod.S_ISREG(st.st_mode):
        return ExecResult(False, "invalid_tool_input", text="not a regular file")
    os.ftruncate(fd, 0)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
    finally:
        if root is not None:
            note_delta(root, os.fstat(fd).st_size - st.st_size)
    return None


def edit(
    p: tuple[Path, list[str]], cmd: str, a: dict, unresolved_root: str = ""
) -> ExecResult:
    root, parts = p
    extra = (str(root), unresolved_root) if unresolved_root else (str(root),)

    def _open(path_parts, flags, **kw):
        return cfiles.open_confined(root, path_parts, flags, extra_roots=extra, **kw)

    def _refused(verb: str, err: OSError) -> ExecResult:
        if isinstance(err, cfiles.LinkEscapeError):
            return ExecResult(
                False,
                "invalid_tool_input",
                text=f"cannot {verb} that path: a link on the way leads outside the container",
            )
        return ExecResult(False, "invalid_tool_input", text=f"cannot {verb} that path")

    name = parts[-1] if parts else ""
    if cmd == "create":
        text = a.get("file_text")
        if not isinstance(text, str):
            return ExecResult(False, "invalid_tool_input", text="file_text required")
        if not parts:
            return ExecResult(False, "invalid_tool_input", text="path is a directory")
        existed = True
        try:
            try:
                fd = _open(parts, os.O_WRONLY)
            except FileNotFoundError:
                existed = False
                fd = _open(parts, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mkdirs=True)
        except IsADirectoryError:
            return ExecResult(False, "invalid_tool_input", text="path is a directory")
        except OSError as err:
            return _refused("write to", err)
        try:
            bad = replace_fd(fd, text.encode(), root)
        finally:
            os.close(fd)
        if bad:
            return bad
        return ExecResult(
            data={
                "type": "text_editor_code_execution_create_result",
                "is_file_update": existed,
            },
            text=f"{'Updated' if existed else 'Created'} {a['path']}",
        )
    try:
        fd = _open(parts, os.O_RDONLY)
    except FileNotFoundError:
        return ExecResult(False, "file_not_found", text=str(a.get("path")))
    except OSError as err:
        return _refused("read", err)
    try:
        mode = os.fstat(fd).st_mode
        if stat_mod.S_ISDIR(mode):
            entries = sorted(os.listdir(fd))
            raw = b""
        elif stat_mod.S_ISREG(mode):
            entries = None
            if os.fstat(fd).st_size > MAX_EDITOR_READ_BYTES:
                return ExecResult(
                    False,
                    "invalid_tool_input",
                    text=f"file is larger than {MAX_EDITOR_READ_BYTES >> 20} MiB: read it with a command instead",
                )
            raw = read_fd(fd)
        else:  # FIFO, device, socket: never read (the open was O_NONBLOCK, a read would block)
            return ExecResult(False, "invalid_tool_input", text="not a regular file")
    finally:
        os.close(fd)
    if cmd == "view":
        if entries is not None:
            names = entries
            body = "\n".join(names)
            return ExecResult(
                data={
                    "type": "text_editor_code_execution_view_result",
                    "file_type": "text",
                    "content": body,
                    "num_lines": len(names),
                    "start_line": 1,
                    "total_lines": len(names),
                },
                text=body,
            )
        ext = os.path.splitext(name)[1].lower()
        if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf"):
            kind = "pdf" if ext == ".pdf" else "image"
            return ExecResult(
                data={
                    "type": "text_editor_code_execution_view_result",
                    "file_type": kind,
                    "content": base64.b64encode(raw).decode(),
                },
                text=f"[{kind} file, {len(raw)} bytes]",
            )
        lines = raw.decode("utf-8", errors="replace").splitlines()
        start, end = 1, len(lines)
        vr = a.get("view_range")
        if (
            isinstance(vr, list)
            and len(vr) == 2
            and all(isinstance(x, int) for x in vr)
        ):
            start = max(1, vr[0])
            end = len(lines) if vr[1] == -1 else min(len(lines), vr[1])
        body = "\n".join(lines[start - 1 : end])[:VIEW_LIMIT]
        return ExecResult(
            data={
                "type": "text_editor_code_execution_view_result",
                "file_type": "text",
                "content": body,
                "num_lines": max(0, end - start + 1),
                "start_line": start,
                "total_lines": len(lines),
            },
            text=body,
        )
    # str_replace
    old, new = a.get("old_str"), a.get("new_str", "")
    if not isinstance(old, str) or not old or not isinstance(new, str):
        return ExecResult(False, "invalid_tool_input", text="old_str required")
    if entries is not None:
        return ExecResult(False, "invalid_tool_input", text="path is a directory")
    text = raw.decode("utf-8", errors="replace")
    n = text.count(old)
    if n != 1:
        return ExecResult(
            False,
            "invalid_tool_input",
            text="old_str matched " + ("nothing" if n == 0 else f"{n} places"),
        )
    start_line = text[: text.index(old)].count("\n") + 1
    try:
        wfd = _open(parts, os.O_WRONLY)
    except OSError as err:
        return _refused("write to", err)
    try:
        bad = replace_fd(wfd, text.replace(old, new, 1).encode(), root)
    finally:
        os.close(wfd)
    if bad:
        return bad
    old_l, new_l = old.split("\n"), new.split("\n")
    return ExecResult(
        data={
            "type": "text_editor_code_execution_str_replace_result",
            "old_start": start_line,
            "old_lines": len(old_l),
            "new_start": start_line,
            "new_lines": len(new_l),
            "lines": [f"-{x}" for x in old_l] + [f"+{x}" for x in new_l],
        },
        text=f"Edited {a['path']}",
    )
