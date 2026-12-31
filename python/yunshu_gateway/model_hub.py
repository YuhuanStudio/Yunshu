"""What the Hugging Face Hub knows of a local checkpoint: which repository it is, who quantized it and with what, the model it
was made from, and that model's own introduction, licence, languages and date.

A quantized build rarely says these itself. The repository is never guessed from its name alone: a candidate counts when the
sizes of its weight files are those on the disk, or when the folder stands where that repository's download goes (an older
revision). From there the way leads up to the model somebody trained: the ``base_model`` links, the "converted from" line of
the card, and for a conversion that names nobody the repository of the same name by an organisation that makes models. Asked once, kept in ``cache/hub`` of the state folder; ``YUNSHU_HUB_LOOKUP`` turns it off, and an offline
Hub (``HF_HUB_OFFLINE``) is not asked. Only public repository names leave this Mac: a folder that is no download and whose name is that of no
known model family is not searched for, and the folder above is named as an owner only for a download or a known organisation.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import random
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from yunshu_engine import settings

logger = logging.getLogger(__name__)

HUB = "https://huggingface.co"
REPO = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}\Z")
API_BYTES, README_BYTES = 8 * 1024 * 1024, 1024 * 1024
KEPT_S, MISSED_S = 30 * 86400, 86400
VERSION = 5  # of the record; a change makes old files be asked again
_WEIGHTS = (".safetensors", ".npz", ".gguf")
_MAX_UP = 4

Fetch = Callable[[str, int], "tuple[bytes, str]"]


# ── reading one repository ───────────────────────────────────────────────────


class UnreachableError(Exception):
    """The Hub did not answer, or asked for patience. Never the same as "it knows nothing"."""


def _ask(url: str, limit: int, fetch: Fetch) -> bytes | None:
    """The body, or None when the Hub says there is no such thing, it is not for everybody or it is longer than we read."""
    from .public_fetch import RefusedError, TooLargeError

    try:
        return fetch(url, limit)[0]
    except RefusedError as exc:
        if exc.status in (400, 401, 403, 404, 410, 451):
            return None
        raise UnreachableError(str(exc)) from exc
    except TooLargeError:
        return None
    # any other refusal (a captive portal's redirect, a DNS answer on this network) is the network's, not the Hub's
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise UnreachableError(str(exc)) from exc


def _json(url: str, fetch: Fetch) -> Any:
    raw = _ask(url, API_BYTES, fetch)
    try:
        return json.loads(raw) if raw else None
    except ValueError:
        return None


def _api(repo: str, fetch: Fetch) -> dict[str, Any] | None:
    data = _json(f"{HUB}/api/models/{quote(repo)}?blobs=true", fetch)
    return data if isinstance(data, dict) and data.get("id") else None


def _readme(repo: str, fetch: Fetch) -> str:
    raw = _ask(f"{HUB}/{quote(repo)}/raw/main/README.md", README_BYTES, fetch)
    return raw.decode("utf-8", errors="replace") if raw else ""


def _found(name: str, limit: int, fetch: Fetch) -> list[str]:
    rows = _json(f"{HUB}/api/models?search={quote(name)}&limit={limit}", fetch)
    return [str(m.get("id")) for m in rows or [] if isinstance(m, dict)]


def _list(value: Any) -> list[str]:
    items = value if isinstance(value, list) else [value]
    return [str(x) for x in items if isinstance(x, str) and x]


def _parents(info: dict[str, Any]) -> tuple[list[str], str | None]:
    """``(repositories it was made from, "quantized" | "finetune" | "adapter" | "merge" | None)``. The Hub writes the relation
    it worked out itself into the tags."""
    for tag in info.get("tags") or []:
        m = re.fullmatch(
            r"base_model:(quantized|finetune|adapter|merge):(.+)", str(tag)
        )
        if m and REPO.match(m.group(2)):
            relation = m.group(1)
            same = [
                str(t).split(":", 2)[2]
                for t in info["tags"]
                if str(t).startswith(f"base_model:{relation}:")
            ]
            return same, relation
    card = info.get("cardData") or {}
    return [b for b in _list(card.get("base_model")) if REPO.match(b)], card.get(
        "base_model_relation"
    )


def _repo_facts(info: dict[str, Any]) -> dict[str, Any]:
    card = info.get("cardData") or {}
    licence = _list(card.get("license"))
    return {
        "repo": info["id"],
        "author": info.get("author") or str(info["id"]).split("/")[0],
        "created": info.get("createdAt"),
        "updated": info.get("lastModified"),
        "license": card.get("license_name") or (licence[0] if licence else None),
        "license_link": card.get("license_link"),
        "languages": _list(card.get("language")),
        "task": info.get("pipeline_tag"),
        "parameters": (info.get("safetensors") or {}).get("total"),
        "gated": bool(info.get("gated")),
    }


# ── which repository is this folder ──────────────────────────────────────────


def local_weights(path: Path) -> dict[str, int]:
    """``{file: bytes}`` of the weight files, links followed (the Hub's own cache is made of links)."""
    out = {}
    for folder, _, names in os.walk(path):
        for name in names:
            if name.endswith(_WEIGHTS):
                f = os.path.join(folder, name)
                try:
                    out[Path(f).relative_to(path).as_posix()] = os.stat(f).st_size
                except OSError:  # a link into a cache that was cleared
                    continue
    return out


def same_files(info: dict[str, Any], mine: dict[str, int]) -> bool:
    """Whether every local weight file is in the repository with the same size. Sizes of several files of gigabytes do not
    agree by chance; a name does."""
    theirs = {s.get("rfilename"): s.get("size") for s in info.get("siblings") or []}
    return bool(mine) and all(theirs.get(name) == size for name, size in mine.items())


def _cache_repo(path: Path) -> str | None:
    """The repository of a folder inside the Hub's own download cache."""
    m = re.search(r"models--([\w.-]+?)--([\w.-]+)", str(path))
    return f"{m.group(1)}/{m.group(2)}" if m else None


def folder_name(path: Path) -> str:
    """The model's name as the folder says it: in the download cache the folder itself is only a revision."""
    repo = _cache_repo(path)
    return repo.split("/")[1] if repo else path.name


def _known_family(path: Path) -> bool:
    from yunshu_engine.model_identity import identity

    return bool(identity(folder_name(path))["family_name"])


def _public_owner(path: Path) -> bool:
    """Whether the folder above may be named to the Hub as an owner: a download's, or an organisation known to make or
    repack models. Anyone else's folder name is private (a user name, a project)."""
    from yunshu_engine.model_identity import converts, makes_models

    owner = path.parent.name
    return (
        (path / ".cache" / "huggingface").is_dir()
        or makes_models(owner)
        or converts(owner)
    )


def _searchable(path: Path) -> bool:
    """Whether the folder's name may be searched for: a download's is a public repository's, else it has to be that of a
    known model family."""
    return (path / ".cache" / "huggingface").is_dir() or _known_family(path)


def candidates(model_id: str, path: Path) -> list[str]:
    """Repositories the folder's own place and card point at, likeliest first."""
    from yunshu_engine import model_origin
    from yunshu_engine.model_identity import linked_repositories, makes_models

    out: list[str] = []
    if cache := _cache_repo(path):
        out.append(cache)
    else:
        if _public_owner(path):
            if model_id.count("/") == 1:
                out.append(model_id)
            out.append(f"{path.parent.name}/{path.name}")
        head, _, rest = path.name.partition("-")
        # "RadixArk-Qwen4-35B-A3B-Dflash2" is RadixArk/Qwen4-35B-A3B-Dflash2
        if makes_models(head):
            out.append(f"{head}/{rest}")
    out += linked_repositories(path)
    if not _is_drafter(path):  # a drafter's base_model is the model it drafts for
        out += model_origin.origin(path)["base_model"]
    return [r for r in dict.fromkeys(out) if REPO.match(r)]


def _is_drafter(path: Path) -> bool:
    try:
        config = json.loads((path / "config.json").read_text())
    except (OSError, ValueError):
        return False
    named = config.get("architectures") if isinstance(config, dict) else None
    return any("Draft" in str(a) or "Assistant" in str(a) for a in named or [])


def _search(name: str, fetch: Fetch) -> list[str]:
    return [
        r
        for r in _found(name, 30, fetch)
        if r.rsplit("/", 1)[-1].lower() == name.lower()
    ]


# ── how it was quantized ─────────────────────────────────────────────────────

# a version stands right behind the program's name: "mlx-vlm version **0.4.3**", "oMLX v0.6.1"
_VERSION = r"[\s*`_(]*(?:version|v|==|>=)?[\s*`_]*(\d+\.\d+(?:\.\w+)*)"
_MLX = r"\b(mlx-(?:vlm|lm|audio|embeddings))\b"
_TOOLS = (
    (re.compile(_MLX + _VERSION), None),
    (re.compile(r"\boMLX" + _VERSION), "oMLX oQ"),
    (re.compile(r"\bmflux" + _VERSION), "mflux"),
    (re.compile(_MLX), None),
    (re.compile(r"\boQ\d[\w.]*\b|\boMLX\b"), "oMLX oQ"),
    (re.compile(r"\bmflux\b"), "mflux"),
)
_METHODS = {
    "gptq": "GPTQ",
    "awq": "AWQ",
    "gguf": "GGUF",
    "bitsandbytes": "bitsandbytes",
    "compressed-tensors": "compressed-tensors",
    "mxfp4": "MXFP4",
}


def quantization_tool(readme: str) -> dict[str, str | None] | None:
    """``{"name", "version"}`` of the program the card says made the build."""
    for pattern, name in _TOOLS:
        m = pattern.search(readme)
        if m:
            last = m.group(m.lastindex) if m.lastindex else None
            tool = name or m.group(1)
            return {"name": tool, "version": last if last != tool else None}
    return None


def _method(info: dict[str, Any]) -> str | None:
    config = (info.get("config") or {}).get("quantization_config") or {}
    name = str(config.get("quant_method") or config.get("mode") or "").lower()
    return _METHODS.get(name) or (name if name and name != "affine" else None)


def _packed(path: Path) -> bool:
    """Whether the weights on this disk are stored in fewer bits, by their own headers."""
    from yunshu_engine.model_card import weight_headers
    from yunshu_engine.model_origin import precision

    return bool(precision(weight_headers(path))["bits"])


def _own_card(path: Path) -> str:
    try:
        return (path / "README.md").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


# ── the way up ───────────────────────────────────────────────────────────────

_FROM = re.compile(
    r"\b(?:converted|quantized|port(?:ed)?|conversion)\b[^\n]{0,120}?\b(?:from|of)\b[^\n]{0,40}?"
    r"(?:huggingface\.co/)?\b([A-Za-z0-9][\w.-]{1,95}/[A-Za-z0-9][\w.-]{1,95})",
    re.I,
)


def _same(a: str, b: str) -> bool:
    """Whether two repositories are one model in different packing, by their names."""
    from yunshu_engine.model_identity import same_name

    return same_name(a.rsplit("/", 1)[-1]) == same_name(b.rsplit("/", 1)[-1])


def _original(name: str, size: int | None, fetch: Fetch) -> dict[str, Any] | None:
    """The repository of this model by an organisation that makes models. A search result counts when its name is the same
    but for the packing words, and its parameter count agrees where both are known."""
    from yunshu_engine.model_identity import makes_models, plain_name

    for repo in _found(plain_name(name), 60, fetch):
        if makes_models(repo.split("/")[0]) and _same(repo, name):
            info = _api(repo, fetch)
            total = ((info or {}).get("safetensors") or {}).get("total")
            if info and (not size or not total or 0.9 < size / total < 1.12):
                return info
    return None


def _above(info: dict[str, Any], fetch: Fetch, search: bool) -> dict[str, Any] | None:
    """The model ``info`` is a quantized or converted copy of; None when it is an original (or a fine-tune: its own model)."""
    from yunshu_engine.model_identity import makes_models

    repo = str(info["id"])
    parents, relation = _parents(info)
    for parent in parents:
        if _same(parent, repo):
            return _api(parent, fetch)
    if makes_models(repo.split("/")[0]):
        return None  # SmolVLM calls the text model inside it its "quantized" parent
    named = _FROM.search(_readme(repo, fetch))
    if named and REPO.match(named.group(1)) and named.group(1) != repo:
        found = _api(named.group(1).rstrip("."), fetch)
        if found:
            return found
    size = (info.get("safetensors") or {}).get("total")
    found = _original(repo.rsplit("/", 1)[-1], size, fetch) if search else None
    if found:
        return found
    # last: a base_model of another name. "Qwen2.5-7B-Instruct-4bit" names Qwen2.5-7B, its original's own line copied
    # (the Hub calls a copy that does not say what it is a "finetune"; its own "quantized" tag says otherwise)
    copy = relation == "quantized" or "quantized" in (info.get("tags") or [])
    return _api(parents[0], fetch) if parents and copy else None


def _made_by(path: Path) -> str | None:
    """``quantized_by`` of the card's header (a common, unofficial field; our own converters write it)."""
    from yunshu_engine.model_origin import front_matter

    by = front_matter(path).get("quantized_by")
    return str(by) if by else None


# ── the record ───────────────────────────────────────────────────────────────


def ask(
    model_id: str, path: Path, fetch: Fetch, *, search: bool = True
) -> dict[str, Any]:
    """Everything the Hub says, as one record. ``repository`` is None when no repository has these files; ``upstream`` is
    still found then through the card's own ``base_model`` or links."""
    from yunshu_engine.model_card import introduction

    mine = local_weights(path)
    known = candidates(model_id, path)
    name = folder_name(path)
    places = {f"{path.parent.name}/{path.name}", _cache_repo(path)}
    here: dict[str, Any] | None = None
    match = None
    seen: dict[str, dict[str, Any]] = {}
    names = known + (_search(name, fetch) if search else [])
    for repo in dict.fromkeys(names):
        info = _api(repo, fetch)
        if info is None:
            continue
        seen[repo] = info
        if same_files(info, mine):
            here, match = info, "files"
            break
        if repo in places:
            here, match = info, "folder"  # its own download folder: an older revision
            break

    record: dict[str, Any] = {
        "version": VERSION,
        "asked": time.time(),
        "repository": None,
        "build": None,
        "finetuned_from": [],
        "upstream": None,
    }
    if here is not None:
        record["repository"] = {**_repo_facts(here), "match": match}
        top = here
    else:
        linked = [r for r in known if r in seen]
        if not linked:
            found = _original(name, None, fetch) if search else None
            if found is None:
                return record
            top = found
        else:
            top = seen[linked[0]]
    start = top["id"]
    for _ in range(0 if _is_drafter(path) else _MAX_UP):
        up = _above(top, fetch, search)
        if up is None or up["id"] == top["id"]:
            break
        top = up
    mine_card = _own_card(path)
    if (here is None and not _is_drafter(path)) or top["id"] != start:
        # the card beside the weights speaks for them; the Hub's may be of a later build
        tool = quantization_tool(mine_card)
        if here is not None and tool is None:
            tool = quantization_tool(_readme(here["id"], fetch))
        packed = _packed(path)
        if here is not None or tool or packed:
            record["build"] = {
                "kind": "quantized" if packed else "converted",
                "by": _repo_facts(here)["author"] if here else _made_by(path),
                "date": here.get("createdAt") if here else None,
                "method": _method(here) if here else None,
                "tool": tool,
            }
    record["finetuned_from"] = [p for p in _parents(top)[0] if not _same(p, top["id"])]
    facts = _repo_facts(top)
    facts["description"] = introduction(
        _readme(top["id"], fetch), str(top["id"]).rsplit("/", 1)[-1]
    )
    record["upstream"] = facts
    return record


# ── cache ────────────────────────────────────────────────────────────────────

_lock = threading.Lock()
_busy: set[str] = set()
_answers: dict[str, tuple[float, tuple[bytes, str]]] = {}


def _file(path: Path) -> Path:
    key = hashlib.sha256(
        json.dumps([str(path), sorted(local_weights(path).items())]).encode()
    ).hexdigest()
    return settings.state_dir() / "cache" / "hub" / f"{key}.json"


_HELD_S = 120.0, 360.0  # spread out, so that one poll never walks every folder again
_held: dict[str, tuple[float, int, str, dict[str, Any] | None]] = {}


def cached(path: Path) -> dict[str, Any] | None:
    """The record on disk, fresh or not; None when the Hub was never asked for these files. Every card asks this on every
    status poll and finding the file walks the folder, so the answer is held until the folder changes, a lookup writes, or
    a few minutes pass."""
    try:
        changed = os.stat(path).st_mtime_ns
    except OSError:
        return None
    key, state = str(path), str(settings.state_dir())
    held = _held.get(key)
    if held and held[1:3] == (changed, state) and time.monotonic() < held[0]:
        return held[3]
    try:
        data: dict[str, Any] | None = json.loads(_file(path).read_text())
    except (OSError, ValueError):
        data = None
    if not (isinstance(data, dict) and data.get("version") == VERSION):
        data = None
    _held[key] = (time.monotonic() + random.uniform(*_HELD_S), changed, state, data)
    return data


def _stale(record: dict[str, Any] | None, path: Path | None = None) -> bool:
    """``path``: asked again at once when its name was not searched for then, and may be now (a family made known since)."""
    if record is None:
        return True
    if path is not None and not record.get("upstream") and not record.get("searched"):
        if _searchable(path):
            return True
    age = time.time() - float(record.get("asked") or 0)
    return age > (KEPT_S if record.get("upstream") else MISSED_S)


def enabled() -> bool:
    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on")
    return settings.get_bool("YUNSHU_HUB_LOOKUP") and not offline


def _once(fetch: Fetch) -> Fetch:
    """``fetch`` that remembers its answers for ten minutes: the original of a family is asked for once, not for each build."""

    def ask_once(url: str, limit: int) -> tuple[bytes, str]:
        with _lock:
            held = _answers.get(url)
        if held and time.monotonic() - held[0] < 600:
            return held[1]
        got = fetch(url, limit)
        with _lock:
            while len(_answers) >= 64:
                _answers.pop(next(iter(_answers)))
            _answers[url] = (time.monotonic(), got)
        return got

    return ask_once


def lookup(
    model_id: str, path: Path, fetch: Fetch | None = None
) -> dict[str, Any] | None:
    """The record, asked for when there is none yet or it is old; None when lookups are off. ``UnreachableError`` when the
    Hub did not answer: nothing is written then, so the next look asks again."""
    if not enabled():
        return None
    record = cached(path)
    if not _stale(record, path):
        return record
    from .public_fetch import get

    search = _searchable(path)
    new = ask(model_id, path, _once(fetch or get), search=search)
    if new["upstream"] is None and record is not None:
        new = {**record, "asked": time.time()}
    new["searched"] = search
    target = _file(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(new, ensure_ascii=False))
    tmp.replace(target)
    _held.pop(str(path), None)
    return new


def warm(models: list[tuple[str, Path]]) -> None:
    """Ask for the models nobody asked for yet, one after another, in the background."""
    if not enabled():
        return
    old = [(i, p) for i, p in models if _stale(cached(p), p)]
    with _lock:
        todo = [(i, p) for i, p in old if str(p) not in _busy]
        _busy.update(str(p) for _, p in todo)
    if not todo:
        return

    def run() -> None:
        try:
            for model_id, path in todo:
                lookup(model_id, path)
                time.sleep(3)  # the Hub counts requests, and nobody waits for this
        except UnreachableError as exc:
            logger.info("Hub lookups stop for now: %s", exc)
        except Exception:  # noqa: BLE001 - a background errand never takes the server down
            logger.warning("Hub lookups stopped", exc_info=True)
        finally:
            with _lock:
                _busy.difference_update(str(p) for _, p in todo)

    threading.Thread(target=run, name="hub-facts", daemon=True).start()
