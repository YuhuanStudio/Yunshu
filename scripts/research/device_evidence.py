"""Fail closed on cross-device comparisons and M3 performance verdicts.

Unlabelled historical receipts predate M3 offload and are M5. New queue outputs
are stamped at collection, so this fallback never promotes new M3 evidence.
"""

from __future__ import annotations

import json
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
    per_arm = [devices(rows) or {"m5"} for rows in arms]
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


CHECKPOINT_WEIGHTS = (".safetensors", ".gguf", ".npz")


def in_checkpoint(path) -> bool:
    """A file inside a model checkpoint directory (one holding weight files): never evidence, never stamped.

    12-18: a conversion / tiny-build job's --out is a model directory, and stamping wrote device keys into its
    config.json, model.safetensors.index.json and tokenizer files (the 4-bit ATD then failed to load)."""
    parent = Path(path).parent
    try:
        return any(c.name.endswith(CHECKPOINT_WEIGHTS) for c in parent.iterdir())
    except OSError:
        return False


def _json_files(p):
    return [
        c
        for c in p.rglob("*")
        if c.is_file() and c.suffix in {".json", ".jsonl"} and not in_checkpoint(c)
    ]


def _sig(child):
    st = child.stat()
    return [st.st_mtime_ns, st.st_size]


def snapshot_outputs(paths):
    """{path: [mtime_ns, size]} of every .json/.jsonl under each output directory, taken before a job."""
    snap = {}
    for path in paths:
        p = Path(path)
        if p.is_dir():
            for child in _json_files(p):
                snap[str(child)] = _sig(child)
    return snap


def stamp_output(path, device, host=None, before=None):
    """Stamp every JSON/JSONL row, including failure artifacts, before publication.

    For a directory, ``before`` (from snapshot_outputs) limits stamping to the files the job
    wrote: new, or changed since the snapshot. A single file is always stamped.
    """
    p = Path(path)
    if p.is_symlink():
        # a link points at a file this job did not write (a model variant's symlinked base files): stamping it writes
        # through the link into the source (12-14: a PLE variant build stamped the production checkpoint's config)
        return
    if p.is_dir():
        for child in _json_files(p):
            if before is not None and _sig(child) == before.get(str(child)):
                continue
            stamp_output(child, device, host)
        return
    if not p.exists() or p.suffix not in {".json", ".jsonl"} or in_checkpoint(p):
        return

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
