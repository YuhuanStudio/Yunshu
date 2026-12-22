"""Fail closed on cross-device comparisons and M3 performance verdicts.

Unlabelled results are rejected; a queue receipt can authenticate a result by hash.
"""

from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path


def devices(rows):
    found = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        if "device" in row:
            value = str(row["device"]).lower()
            if value not in {"m3", "m5"}:
                raise ValueError(f"unknown evidence device {value!r}")
            found.add(value)
        for value in row.values():
            if isinstance(value, dict):
                found.update(devices([value]))
            elif isinstance(value, list):
                found.update(devices(value))
    return found


def require_same_device(*arms, performance=False):
    per_arm = [devices(rows) for rows in arms]
    if any(not arm for arm in per_arm):
        raise ValueError("evidence has no device stamp or verified receipt")
    if performance:
        for rows in arms:
            if any(isinstance(row, dict) and not devices([row]) for row in rows):
                raise ValueError("evidence has no device stamp or verified receipt")
    all_devices = set().union(*per_arm)
    if len(all_devices) != 1:
        raise ValueError(
            "mixed-device arms refused: both arms must run on the same device"
        )
    device = next(iter(all_devices))
    if performance and device != "m5":
        raise ValueError(
            "M3 portability evidence (not M5): performance verdict refused"
        )
    return device


def evidence_device(path):
    """Get a result's device from a stamp or a hash-matched queue receipt."""
    p = Path(path)
    text = p.read_text()
    try:
        payload = json.loads(text)
        rows = payload if isinstance(payload, list) else [payload]
    except ValueError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    found = devices(rows)
    if found:
        if len(found) != 1:
            raise ValueError(f"mixed-device evidence in {p}")
        return next(iter(found))
    candidates = [(p.with_name(p.name + ".device.json"), p.parent)]
    candidates.extend(
        (parent / "gpuq_device.json", parent)
        for parent in (p.parent, *p.parent.parents)
    )
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    for receipt, root in candidates:
        if not receipt.is_file():
            continue
        record = json.loads(receipt.read_text())
        relative = str(p.relative_to(root))
        if any(
            item.get("path") == relative and item.get("sha256") == digest
            for item in record.get("files", [])
        ):
            device = record.get("device")
            if device not in {"m3", "m5"}:
                raise ValueError(f"invalid device receipt for {p}")
            return device
    raise ValueError(f"no device stamp or matching receipt for {p}")


CHECKPOINT_WEIGHTS = (".safetensors", ".gguf", ".npz")


def in_checkpoint(path, root=None) -> bool:
    """Only inspect checkpoint ancestors within the declared output."""
    parent = Path(path).parent
    root = Path(root) if root is not None else parent
    for ancestor in (parent, *parent.parents):
        try:
            if any(c.name.endswith(CHECKPOINT_WEIGHTS) for c in ancestor.iterdir()):
                return True
        except OSError:
            pass
        if ancestor == root:
            break
    return False


def _json_files(root):
    return [
        c
        for c in root.rglob("*")
        if c.is_file()
        and not c.is_symlink()
        and c.suffix in {".json", ".jsonl"}
        and c.name != "gpuq_device.json"
        and not c.name.endswith(".device.json")
        and not _protected(c, root)
        and not in_checkpoint(c, root)
    ]


def _protected(path, root):
    """Only protect paths below the output root; never follow symlinks."""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return True
    return any(
        part.lower() in {"home", "cache", ".cache", "model", "models"} for part in parts
    )


def _sig(child):
    st = child.stat()
    return [st.st_mtime_ns, st.st_size]


def snapshot_outputs(paths):
    """Snapshot candidate result files before a job starts."""
    snap = {}
    for path in paths:
        p = Path(path)
        if p.is_symlink():
            continue
        files = (
            _json_files(p)
            if p.is_dir()
            else [p]
            if p.is_file() and p.suffix in {".json", ".jsonl"}
            else []
        )
        for child in files:
            snap[str(child)] = _sig(child)
    return snap


def stamp_output(path, device, host=None, before=None, job_id=None):
    """Stamp changed results and record their hashes in an output receipt."""
    p = Path(path)
    host = host or socket.gethostname()
    if p.is_symlink():
        return
    # an output nobody wrote stays missing; in an empty folder the digest does not count the receipt
    if not p.exists():
        return
    is_dir = p.is_dir()
    if is_dir:
        files = _json_files(p)
        receipt = p / "gpuq_device.json"
        root = p
    else:
        files = (
            [p]
            if p.is_file()
            and p.suffix in {".json", ".jsonl"}
            and not in_checkpoint(p, p.parent)
            else []
        )
        receipt = p.with_name(p.name + ".device.json")
        root = p.parent
    written = []
    for child in files:
        if before is not None and _sig(child) == before.get(str(child)):
            continue
        _stamp_file(child, device, host)
        written.append(
            {
                "path": str(child.relative_to(root)),
                "sha256": hashlib.sha256(child.read_bytes()).hexdigest(),
            }
        )
    receipt.write_text(
        json.dumps(
            {"device": device, "host": host, "job_id": job_id, "files": written},
            indent=2,
        )
        + "\n"
    )


def _stamp_file(p, device, host):
    def stamp(value):
        if isinstance(value, dict):
            # Preserve source evidence when a local analysis consumes remote rows.
            # Collection records execution separately; it must never relabel an M3
            # measurement as M5 merely because its report ran on the M5.
            value.setdefault("device", device)
            value["execution_device"] = device
            value.setdefault("remote_host", host)
            for child in list(value.values()):
                if isinstance(child, (dict, list)):
                    stamp(child)
        elif isinstance(value, list):
            for child in value:
                stamp(child)

    text = p.read_text()
    whole = None
    if p.suffix == ".json":
        try:
            whole = json.loads(text)
        except ValueError:
            # a .json file holding JSON lines (a probe's row log) is stamped as JSONL: a stamp must never fail the job
            # whose output it is (12-19: two int8 A/B jobs were marked failed after printing complete)
            whole = None
    if whole is None:
        lines = []
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                lines.append(line)
                continue
            stamp(row)
            lines.append(json.dumps(row))
        p.write_text("\n".join(lines) + "\n")
    else:
        row = whole
        stamp(row)
        # keep a one-line record one line: gpuq --expect-complete looks for a complete=true line
        one_line = "\n" not in text.strip()
        p.write_text(
            (json.dumps(row) if one_line else json.dumps(row, indent=2)) + "\n"
        )
