"""Atomic local JSON persistence for Evals, following chat_store's storage protocol."""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import cast

from yunshu_engine import settings

from .conversations_store import ConversationError, check_metadata
from .stores._jsonstore import atomic_write, atomic_write_json
from .stores._jsonstore import new_id as new_id

_lock = threading.RLock()
_ID = re.compile(r"^(eval|evalrun)_[0-9a-f]{24}$")


def _line(item: dict) -> bytes:
    return json.dumps(item, ensure_ascii=False, allow_nan=False).encode() + b"\n"


def _read_items(path: Path) -> list[dict]:
    items: list[dict] = []
    try:
        lines = path.read_bytes().split(b"\n")
    except FileNotFoundError:
        return items
    for raw in lines:
        if raw:
            try:
                items.append(json.loads(raw))
            except ValueError:
                break  # a torn last line from a crash
    return items


class EvalStore:
    def __init__(self, root: Path):
        self.root = root

    def path(self, id: str) -> Path:
        if not _ID.fullmatch(id):
            raise ConversationError(404, "Eval or run not found", "not_found")
        return self.root / f"{id}.json"

    def _side(self, id: str, kind: str) -> Path:
        # not *.json: the id globs never see a sidecar
        return self.root / f"{id}.{kind}"

    def header(self, id: str) -> dict:
        """The record as stored: a run that has made progress keeps its rows and output items in sidecars."""
        with _lock:
            try:
                return cast(dict, json.loads(self.path(id).read_text()))
            except (FileNotFoundError, json.JSONDecodeError):
                raise ConversationError(
                    404, "Eval or run not found", "not_found"
                ) from None

    def get(self, id: str, full: bool = True) -> dict:
        with _lock:
            rec = self.header(id)
            if full and rec.get("_split"):
                rec["_rows"] = json.loads(self._side(id, "rows").read_text())
                rec["_outputs"] = _read_items(self._side(id, "items"))
            return rec

    def save(self, rec: dict) -> dict:
        with _lock:
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.path(rec["id"])
            atomic_write_json(path, rec, allow_nan=False)
        return copy.deepcopy(rec)

    def change(self, id: str, **changes) -> dict:
        with _lock:
            # a split run stays split: its sidecars are not rewritten
            rec = self.header(id)
            rec.update(changes)
            return self.save(rec)

    def rows(self, prefix: str) -> list[dict]:
        with _lock:
            rows = [self.header(p.stem) for p in self.root.glob(f"{prefix}_*.json")]
        return sorted(rows, key=lambda r: (r["created_at"], r["id"]))

    def delete(self, id: str) -> None:
        with _lock:
            self.header(id)
            self.path(id).unlink()
            self._drop_sidecars(id)

    def _drop_sidecars(self, id: str) -> None:
        for kind in ("rows", "items"):
            self._side(id, kind).unlink(missing_ok=True)

    def create_run(self, rec: dict) -> dict:
        # Serialize parent existence with child creation and cascade deletion.
        with _lock:
            self.get_eval(rec["eval_id"])
            return self.save(rec)

    def save_progress(self, rec: dict, new_item: dict | None = None) -> None:
        """Persist a run after one more output item: append the item to its JSONL sidecar and rewrite only
        the small header (status, counts, tallies). The rows are written once. Cost is O(1) in the run size."""
        with _lock:
            self.get_eval(rec["eval_id"])
            stored = self.header(rec["id"])
            if stored.get("eval_id") != rec["eval_id"]:
                raise ConversationError(404, "Run not found", "not_found")
            # first progress: move rows and the items so far out of the record
            if not stored.get("_split"):
                atomic_write_json(
                    self._side(rec["id"], "rows"), rec["_rows"], allow_nan=False
                )
                atomic_write(
                    self._side(rec["id"], "items"),
                    b"".join(_line(i) for i in rec["_outputs"]),
                )
            elif new_item is not None:
                with open(self._side(rec["id"], "items"), "ab") as f:
                    f.write(_line(new_item))
                    f.flush()
                    os.fsync(f.fileno())
            head = {k: v for k, v in rec.items() if k not in ("_rows", "_outputs")}
            head["_split"] = True
            atomic_write_json(self.path(rec["id"]), head, allow_nan=False)

    def delete_eval(self, id: str) -> list[str]:
        with _lock:
            self.get_eval(id)
            children = [r["id"] for r in self.rows("evalrun") if r["eval_id"] == id]
            # Unlink the parent first. Recovery removes child leftovers if a
            # process crashes partway through this multi-file cascade.
            self.path(id).unlink()
            for rid in children:
                self.path(rid).unlink(missing_ok=True)
                self._drop_sidecars(rid)
            return children

    def get_eval(self, id: str) -> dict:
        if not id.startswith("eval_"):
            raise ConversationError(404, "Eval not found", "not_found")
        return self.get(id)

    def create_eval(self, body: dict, owner: str = "") -> dict:
        config = body["data_source_config"]
        schema: dict = {
            "type": "object",
            "properties": {"item": config.get("item_schema", {"type": "object"})},
            "required": ["item"],
        }
        if config.get("include_sample_schema"):
            schema["properties"]["sample"] = {
                "type": "object",
                "properties": {"output_text": {"type": "string"}},
            }
        public_config = {"type": config["type"], "schema": schema}
        if "metadata" in config:
            public_config["metadata"] = config["metadata"]
        return self.save(
            {
                **body,
                "_config": config,
                "_owner": owner,
                "data_source_config": public_config,
                "id": new_id("eval"),
                "object": "eval",
                "created_at": int(time.time()),
                "updated_at": int(time.time()),
                "name": body.get("name") or "",
                "metadata": check_metadata(body.get("metadata")),
            }
        )

    def run(self, eid: str, rid: str) -> dict:
        self.get_eval(eid)
        rec = self.get(rid)
        if rec.get("eval_id") != eid:
            raise ConversationError(404, "Run not found", "not_found")
        return rec


def get_store() -> EvalStore:
    root = settings.get("YUNSHU_EVALS_DIR") or str(Path.home() / ".yunshu" / "evals")
    return EvalStore(Path(root).expanduser())


def public(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def page(rows: list[dict], *, limit=20, order="asc", after=None) -> dict:
    if order == "desc":
        rows = rows[::-1]
    if after:
        ids = [r["id"] for r in rows]
        if after not in ids:
            raise ConversationError(
                400, "Unknown pagination cursor", "invalid_value", "after"
            )
        rows = rows[ids.index(after) + 1 :]
    data = [public(r) for r in rows[:limit]]
    return dict(
        object="list",
        data=data,
        has_more=len(rows) > limit,
        first_id=data[0]["id"] if data else None,
        last_id=data[-1]["id"] if data else None,
    )


def stored_completions(viewer: tuple[str, bool] | None = None) -> list[dict]:
    """The stored chat completions (chat_store's atomic <created>_<chatcmpl-id>.json records)."""
    from .chat_store import get_store as chat_store

    return chat_store().records(viewer)
