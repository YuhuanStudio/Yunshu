"""Local store behind stored chat completions (``store=true``).

Layout under the store root (default ``~/.yunshu/chat_completions``)::

    <created>_<id>.json   {"completion": {...ChatCompletion...}, "messages": [...input messages...]}

One JSON file per completion, atomic writes, the oldest completions are evicted past
``YUNSHU_CHAT_COMPLETIONS_MAX``. Ids are validated before they touch a path.
"""

from __future__ import annotations

import bisect
import copy
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, cast

from yunshu_engine import paths, settings

from .ownership import may_access
from .stores._jsonstore import (
    StoreError,
    atomic_write_json,
)
from .stores._jsonstore import check_metadata as _check_metadata

_ID_RE = re.compile(r"^chatcmpl-[A-Za-z0-9_-]{1,64}$")
_lock = threading.RLock()


class ChatStoreError(StoreError):
    pass


def check_metadata(metadata: Any) -> dict[str, str]:
    return _check_metadata(metadata, ChatStoreError)


def _not_found(cid: str) -> ChatStoreError:
    return ChatStoreError(
        404, f"No stored chat completion found with id '{str(cid)[:80]}'", "not_found"
    )


def input_messages(messages: list[dict]) -> list[dict]:
    """The request messages in the stored shape: an id each, plus ``content_parts`` for array content."""
    out: list[dict] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        q = {k: copy.deepcopy(v) for k, v in m.items() if v is not None}
        q["id"] = f"msg_{secrets.token_hex(12)}"
        content = m.get("content")
        if isinstance(content, list):
            parts = [
                p
                for p in content
                if isinstance(p, dict) and p.get("type") in ("text", "image_url")
            ]
            q["content_parts"] = copy.deepcopy(parts)
            q["content"] = (
                "".join(p.get("text", "") for p in parts if p.get("type") == "text")
                or None
            )
        else:
            q["content_parts"] = None
        out.append(q)
    return out


class ChatCompletionStore:
    def __init__(self, root: Path, max_items: int):
        self.root = root
        self.max_items = max_items
        self._names: list[str] | None = None
        self._by_id: dict[str, str] | None = None
        self._stamp: int | None = None

    # -- files --
    def _scan(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.glob("*.json") if "_" in p.name)

    def _index(self) -> list[str]:
        """The stored file names, oldest first. Built once and kept in step with save / delete; a change made by
        someone else (the directory mtime moved) rebuilds it, so save / get / list never glob or sort per call."""
        try:
            stamp = self.root.stat().st_mtime_ns
        except OSError:
            stamp = None
        if self._names is None or stamp != self._stamp:
            self._names = self._scan()
            self._by_id = {}
            for n in self._names:
                self._by_id.setdefault(n.split("_", 1)[1][: -len(".json")], n)
            self._stamp = stamp
        return self._names

    def _touched(self) -> None:
        try:
            self._stamp = self.root.stat().st_mtime_ns
        except OSError:
            self._stamp = None

    def _files(self) -> list[Path]:
        return [self.root / n for n in self._index()]

    def records(self, viewer: tuple[str, bool] | None = None) -> list[dict]:
        """Every readable stored record (``{"completion": ..., "messages": [...]}``), oldest first, for readers that
        scan the whole store (evals' ``stored_completions`` source). A record deleted meanwhile is skipped."""
        rows = []
        for p in self._files():
            if not re.fullmatch(
                r"[0-9]+(-[0-9]+)?_chatcmpl-[A-Za-z0-9_-]{1,64}\.json", p.name
            ):
                continue
            try:
                rec = self._load(p)
            except FileNotFoundError:
                continue  # concurrent deletion or retention eviction
            if (
                isinstance(rec, dict)
                and isinstance(rec.get("completion"), dict)
                and isinstance(rec.get("messages"), list)
                and (viewer is None or may_access(rec.get("owner"), *viewer))
            ):
                rows.append(rec)
        return rows

    def _path_of(self, cid: str) -> Path | None:
        if not _ID_RE.match(cid or ""):
            return None
        self._index()
        assert self._by_id is not None
        name = self._by_id.get(cid)
        return self.root / name if name else None

    def _load(self, p: Path) -> dict:
        return cast(dict, json.loads(p.read_text()))

    def _write(self, p: Path, rec: dict) -> None:
        atomic_write_json(p, rec)

    # -- operations --
    def _owned(self, cid: str, viewer: tuple[str, bool] | None) -> tuple[Path, dict]:
        """The record ``cid`` as ``viewer`` (actor, admin) may see it; a foreign one reads as not found."""
        p = self._path_of(cid)
        if p is None:
            raise _not_found(cid)
        rec = self._load(p)
        if viewer is not None and not may_access(rec.get("owner"), *viewer):
            raise _not_found(cid)
        return p, rec

    def save(
        self,
        completion: dict,
        messages: list[dict],
        metadata: dict | None,
        owner: str = "",
    ) -> None:
        cid = completion.get("id")
        if not isinstance(cid, str) or not _ID_RE.match(cid):
            return
        comp = copy.deepcopy(completion)
        comp["metadata"] = check_metadata(metadata)
        created = int(comp.get("created") or 0)
        with _lock:
            self.root.mkdir(parents=True, exist_ok=True)
            # created (seconds) then the store time in ns: completions of one second list in the
            # order they were stored, not in random id order
            self._index()
            assert self._names is not None and self._by_id is not None
            name = f"{created:012d}-{time.time_ns():020d}_{cid}.json"
            self._write(
                self.root / name,
                {
                    "completion": comp,
                    "messages": input_messages(messages),
                    "owner": owner,
                },
            )
            bisect.insort(self._names, name)
            self._by_id.setdefault(cid, name)
            drop = max(0, len(self._names) - self.max_items)
            for old in self._names[:drop]:
                (self.root / old).unlink(missing_ok=True)
                oid = old.split("_", 1)[1][: -len(".json")]
                if self._by_id.get(oid) == old:
                    del self._by_id[oid]
            del self._names[:drop]
            self._touched()

    def get(self, cid: str, *, viewer: tuple[str, bool] | None = None) -> dict:
        with _lock:
            return cast(dict, self._owned(cid, viewer)[1]["completion"])

    def update_metadata(
        self, cid: str, metadata: Any, *, viewer: tuple[str, bool] | None = None
    ) -> dict:
        meta = check_metadata(metadata)
        with _lock:
            p, rec = self._owned(cid, viewer)
            rec["completion"]["metadata"] = meta
            self._write(p, rec)
            self._touched()
            return cast(dict, rec["completion"])

    def delete(self, cid: str, *, viewer: tuple[str, bool] | None = None) -> None:
        with _lock:
            p = self._owned(cid, viewer)[0]
            p.unlink(missing_ok=True)
            # rebuilt on next use (a second record with the same id may now show)
            self._names = None

    @staticmethod
    def _page(
        rows: list[dict], ids: list[str], *, limit: int, order: str, after: str | None
    ) -> dict:
        if order == "desc":
            rows = rows[::-1]
            ids = ids[::-1]
        if after:
            if after not in ids:
                raise ChatStoreError(
                    400, f"after id '{after[:80]}' not found", "invalid_value", "after"
                )
            i = ids.index(after) + 1
            rows, ids = rows[i:], ids[i:]
        more = len(rows) > limit
        rows = rows[:limit]
        return {
            "object": "list",
            "data": rows,
            "first_id": rows[0]["id"] if rows else None,
            "last_id": rows[-1]["id"] if rows else None,
            "has_more": more,
        }

    def list(
        self,
        *,
        limit: int = 20,
        order: str = "asc",
        after: str | None = None,
        model: str | None = None,
        metadata: dict[str, str] | None = None,
        viewer: tuple[str, bool] | None = None,
    ) -> dict:
        restricted = viewer is not None and not viewer[1]
        if not model and not metadata and not restricted:
            return self._list_page(limit=limit, order=order, after=after)
        with _lock:
            recs = [self._load(p) for p in self._files()]
        comps = [
            r["completion"]
            for r in recs
            if viewer is None or may_access(r.get("owner"), *viewer)
        ]
        if model:
            comps = [c for c in comps if c.get("model") == model]
        if metadata:
            comps = [
                c
                for c in comps
                if all(
                    (c.get("metadata") or {}).get(k) == v for k, v in metadata.items()
                )
            ]
        return self._page(
            comps, [c["id"] for c in comps], limit=limit, order=order, after=after
        )

    def _list_page(self, *, limit: int, order: str, after: str | None) -> dict:
        """An unfiltered page: the order comes from the index, only the page's files are read."""
        with _lock:
            names = list(self._index())
            if order == "desc":
                names.reverse()
            ids = [n.split("_", 1)[1][: -len(".json")] for n in names]
            if after:
                if after not in ids:
                    raise ChatStoreError(
                        400,
                        f"after id '{after[:80]}' not found",
                        "invalid_value",
                        "after",
                    )
                i = ids.index(after) + 1
                names = names[i:]
            rows = [self._load(self.root / n)["completion"] for n in names[: limit + 1]]
        more = len(rows) > limit
        rows = rows[:limit]
        return {
            "object": "list",
            "data": rows,
            "first_id": rows[0]["id"] if rows else None,
            "last_id": rows[-1]["id"] if rows else None,
            "has_more": more,
        }

    def list_messages(
        self,
        cid: str,
        *,
        limit: int = 20,
        order: str = "asc",
        after: str | None = None,
        viewer: tuple[str, bool] | None = None,
    ) -> dict:
        with _lock:
            msgs = self._owned(cid, viewer)[1]["messages"]
        return self._page(
            msgs, [m["id"] for m in msgs], limit=limit, order=order, after=after
        )


_store: ChatCompletionStore | None = None


def get_store() -> ChatCompletionStore:
    global _store
    root = settings.get("YUNSHU_CHAT_COMPLETIONS_DIR") or str(
        paths.home() / "chat_completions"
    )
    root = str(Path(str(root)).expanduser())
    with _lock:
        mx = int(settings.get("YUNSHU_CHAT_COMPLETIONS_MAX"))
        if _store is None or str(_store.root) != root:
            _store = ChatCompletionStore(Path(root), mx)
        else:
            _store.max_items = mx
        return _store


def reset_store() -> None:
    global _store
    _store = None


# -- stream reassembly --


def completion_from_chunks(chunks: list[dict]) -> dict | None:
    """Fold chat.completion.chunk objects of a finished stream into one chat.completion."""
    if not chunks:
        return None
    first = chunks[0]
    choices: dict[int, dict] = {}
    usage = None
    for ch in chunks:
        if isinstance(ch.get("usage"), dict):
            usage = ch["usage"]
        for c in ch.get("choices") or []:
            i = int(c.get("index", 0))
            slot = choices.setdefault(
                i,
                {
                    "index": i,
                    "message": {"role": "assistant", "content": None, "refusal": None},
                    "finish_reason": None,
                    "logprobs": None,
                },
            )
            d = c.get("delta") or {}
            msg = slot["message"]
            if d.get("content"):
                msg["content"] = (msg["content"] or "") + d["content"]
            for k in ("reasoning_content", "reasoning"):
                if d.get(k):
                    msg[k] = (msg.get(k) or "") + d[k]
            if d.get("function_call"):
                fn = msg.setdefault("function_call", {"name": "", "arguments": ""})
                for key in ("name", "arguments"):
                    fn[key] += d["function_call"].get(key) or ""
            for tc in d.get("tool_calls") or []:
                calls = msg.setdefault("tool_calls", [])
                idx = int(tc.get("index", len(calls)))
                while len(calls) <= idx:
                    calls.append(
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                    )
                cur = calls[idx]
                if tc.get("id"):
                    cur["id"] = tc["id"]
                if tc.get("type") == "custom" or "custom" in cur:
                    cur.pop("function", None)
                    cur["type"] = "custom"
                    custom = cur.setdefault("custom", {"name": "", "input": ""})
                    for key in ("name", "input"):
                        custom[key] += (tc.get("custom") or {}).get(key) or ""
                    continue
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["function"]["arguments"] += fn["arguments"]
            if c.get("finish_reason"):
                slot["finish_reason"] = c["finish_reason"]
            lp = c.get("logprobs")
            if isinstance(lp, dict) and lp.get("content"):
                cur_lp = slot["logprobs"] or {"content": [], "refusal": None}
                cur_lp["content"].extend(lp["content"])
                slot["logprobs"] = cur_lp
    if not choices:
        return None
    out = {
        "id": first.get("id"),
        "object": "chat.completion",
        "created": first.get("created"),
        "model": first.get("model"),
        "choices": [choices[i] for i in sorted(choices)],
    }
    if first.get("service_tier"):
        out["service_tier"] = first["service_tier"]
    if first.get("system_fingerprint"):
        out["system_fingerprint"] = first["system_fingerprint"]
    if usage:
        out["usage"] = usage
    return out
