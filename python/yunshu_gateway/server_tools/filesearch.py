"""``file_search``: retrieval over the caller's uploaded files (Files store), ranked with the local embedder when one is resident.

OpenAI's tool searches vector stores; this server has no vector store API, so the tool takes file ids (``file_ids``, or file
ids placed in ``vector_store_ids``) and, when none are given, searches every file the caller may read. Text files and the
text layer of PDFs are chunked (1200 characters, 240 overlap) and ranked with BM25 fused with the resident embedding model
(``research.rank``: dense ranking only when an embedding model is already loaded, never loaded for this). A result's ``url`` is
``file:<id>`` so the loop turns a ``[n]`` marker into a ``file_citation`` annotation.
"""

from __future__ import annotations

import logging
from collections import OrderedDict

from .. import file_ingest, file_refs
from ..files_store import ACCESS, FileNotFound, get_store
from .research.chunk import chunks
from .research.rank import rank
from .search import Passage, SearchResult

logger = logging.getLogger(__name__)
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_FILES = 50
FILE_URL = "file:"
_cache: OrderedDict[tuple[str, int], tuple[str, list[Passage]]] = OrderedDict()
_CACHE_MAX = 64
_INDEX_MAX_CHARS = 16 * 1024 * 1024


def is_file_id(value: str) -> bool:
    from ..files_store import valid_id

    return isinstance(value, str) and valid_id(value) and value.startswith("file")


def visible_files(file_ids: list[str] | None) -> list[dict]:
    """File metas the caller may read: the named ones (404 -> FileNotFound) or every live file."""
    store = get_store()
    access = ACCESS.get()
    if file_ids:
        return [
            store.get_meta_for(fid, *access) if access else store.get_meta(fid)
            for fid in file_ids
        ]
    metas = store.list()
    if access:
        from ..ownership import may_access

        metas = [m for m in metas if may_access(m.get("owner"), *access)]
    return metas[:MAX_FILES]


def _passages(meta: dict) -> tuple[str, list[Passage]]:
    key = (meta["id"], int(meta.get("bytes") or 0))
    hit = _cache.get(key)
    if hit:
        _cache.move_to_end(key)
        return hit
    name = meta.get("filename") or meta["id"]
    mime = meta.get("mime_type") or ""
    raw = file_refs.read_file_bytes(meta["id"])
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("too large")
    if file_ingest.is_text_mime(mime) or name.lower().endswith(
        (".txt", ".md", ".csv", ".json", ".log")
    ):
        text = raw.decode("utf-8", errors="replace")
    elif mime == "application/pdf" or raw.startswith(b"%PDF"):
        # indexed, not put in a prompt: far more than one message may hold
        text, _ = file_ingest.pdf_text_block(name, raw, _INDEX_MAX_CHARS)
    else:
        raise ValueError("unsupported type")
    value = (name, chunks(text))
    _cache[key] = value
    while len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)
    return value


async def search_files(
    query: str,
    *,
    file_ids: list[str] | None = None,
    max_results: int = 5,
    engines=None,
) -> list[SearchResult]:
    import asyncio

    flat: list[Passage] = []
    owner: list[tuple[str, str]] = []
    skipped = 0
    for meta in visible_files(file_ids):
        try:
            name, ps = await asyncio.to_thread(_passages, meta)
        except FileNotFound:
            raise
        except Exception:  # noqa: BLE001 - one unreadable file never fails the search
            skipped += 1
            logger.debug("file_search skipped %s", meta.get("id"), exc_info=True)
            continue
        for p in ps:
            flat.append(p)
            owner.append((meta["id"], name))
    if not flat:
        return []
    order = await rank(query, flat, engines=engines)
    out: list[SearchResult] = []
    for i in order[: max(1, min(int(max_results), 20))]:
        fid, name = owner[i]
        p = flat[i]
        out.append(
            SearchResult(
                title=name,
                url=FILE_URL + fid,
                snippet=p.text[:600],
                passages=[p],
            )
        )
    return out


def citation_fields(url: str) -> tuple[str, str] | None:
    """``(file_id, ...)`` of a ``file:<id>`` result url."""
    return (url[len(FILE_URL) :], "") if url.startswith(FILE_URL) else None
