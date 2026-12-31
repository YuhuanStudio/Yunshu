"""A model's human identity: display name, developer and family label.

The checkpoint directory name is an id (``gemma-4-e2b-it-4bit``), not a name. The display name is that id with the
packaging words removed (quantisation, format, runtime suffixes) and the rest spelled the way the model's makers spell
it ("Gemma 4 E2B IT"). The developer and family come from ``config.json`` (``model_type`` / architecture) through a
small table. ``~/.yunshu/model_catalog.json`` overrides any of the three per id (case-insensitive):

    {"my-finetune-4bit": {"display_name": "Acme Chat 1", "developer": "Acme", "family": "Acme Chat"}}

No MLX import; pure string work, cheap per call.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

# Packaging words, never part of a model's name.
_PACKAGING = re.compile(
    r"^(mlx|mflux|affine\d*|gguf|awq|gptq|bf16|fp16|fp32|f16|f32|\d+bit|\d+b?-?bit|oq\d\S*|q\d\S*|mtp|ple|ssd|dflash\d*|"
    r"int\d+|mxfp\d|nvfp\d|w\d+a\d+|g\d+|multishard|candidate|consistent)$",
    re.IGNORECASE,
)
# Tokens spelled in capitals.
_ACRONYMS = {
    "it",
    "vl",
    "ocr",
    "tts",
    "asr",
    "moe",
    "llm",
    "vlm",
    "sts",
    "gpt",
    "pt",
    "rl",
    "dpo",
    "sft",
    "xl",
    "tdt",
    "csm",
    "snac",
    "hd",
}
# Names whose own spelling the token rules would break.
_SIZE = re.compile(r"^[a-z]?\d+(\.\d+)?[bkmt]$", re.IGNORECASE)  # 0.8B, 27B, e2b, 82M
_ORG_PREFIX = re.compile(r"^[^/]+/")

# model_type prefix -> (developer, family). First match wins; the longest prefixes come first.
# Name tokens that identify a family when config.json says nothing (image / speech pipelines have no model_type).

# Hub organisation (the owner part of "org/name" in a card's base_model or its links) -> developer.
# Owners that only re-host or convert a model: never the developer.
_PORTERS = {
    "mlx-community",
    "collections",
    "spaces",
    "datasets",
    "production",
    "models",
    "unsloth",
    "lmstudio-community",
}
_HUB_LINK = re.compile(r"huggingface\.co/([\w.-]+)/([\w.-]+)")
_BASE_MODEL = re.compile(
    r"^base_model:[ \t]*(.*(?:\n(?:[ \t]+-.*|[ \t]+\S.*))*)", re.MULTILINE
)

# The family / developer tables are data (model_families.json), not branches in code: model_type prefix -> developer,
# name stems for pipelines with no model_type, Hugging Face organisation -> developer, and name spellings.
_DATA = json.loads(
    (Path(__file__).with_name("model_families.json")).read_text(encoding="utf-8")
)
_SPELLING: dict[str, str] = _DATA["spelling"]
_FAMILIES: list[list[str]] = _DATA["families"]
_NAME_FAMILIES: list[list[str]] = _DATA["name_families"]
_HUB_ORGS: dict[str, str] = _DATA["hub_orgs"]
_PICTURE_NAMES: dict[str, str] = _DATA["picture_names"]

_CATALOG_LOCK = threading.Lock()
_CATALOG: tuple[float, dict[str, dict[str, str]]] | None = None


def _catalog() -> dict[str, dict[str, str]]:
    """The user's override file, reread when its mtime changes."""
    global _CATALOG
    from . import paths

    path = paths.home() / "model_catalog.json"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    with _CATALOG_LOCK:
        if _CATALOG is not None and _CATALOG[0] == mtime:
            return _CATALOG[1]
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        entries = {
            str(k).lower(): {
                f: str(v[f])
                for f in ("display_name", "developer", "family")
                if isinstance(v.get(f), str)
            }
            for k, v in (raw.items() if isinstance(raw, dict) else ())
            if isinstance(v, dict)
        }
        _CATALOG = (mtime, entries)
        return entries


def _token(tok: str) -> str:
    low = tok.lower()
    if low in _ACRONYMS:
        return tok.upper()
    if _SIZE.match(tok):
        return tok.upper()
    if tok.isalpha() and tok.islower():
        return tok.capitalize()
    return tok


def derive_display_name(model_id: str) -> str:
    """The id without org prefix and packaging words, spelled as a name ("Qwen2.5-7B-Instruct-4bit" -> "Qwen2.5 7B Instruct")."""
    model_id = str(model_id)
    base = _ORG_PREFIX.sub("", model_id.strip()).rsplit("/", 1)[-1]
    low = base.lower()
    # A leading family spelled with a hyphen ("Z-Image") stays one word.
    lead = ""
    for key, spelled in _SPELLING.items():
        if "-" in key and re.match(re.escape(key) + r"(?![a-z0-9])", low):
            lead, base = spelled, base[len(key) :]
            break
    # "MiniCPM-o-5_5" is version 5.5: a repository name may not hold every dot
    base = re.sub(r"(?<=[-_ ]\d)_(?=\d+(?:[-_ ]|$))", ".", base)
    tokens = [t for t in re.split(r"[-_ ]+", base) if t]
    kept = [t for t in tokens if not _PACKAGING.match(t)]
    words = [_SPELLING.get(t.lower(), _token(t)) for t in kept]
    name = " ".join(([lead] if lead else []) + words).strip()
    return name or model_id.rsplit("/", 1)[-1]


def _without_width(name: str, path: Path) -> str:
    """ "Drama 3 4" is Drama 3 packed to 4 bits: a last bare number that is the width of the weights is no part of the name.
    A name of one word before it keeps it ("Phi 4")."""
    words = name.split(" ")
    if len(words) < 3 or not words[-1].isdigit():
        return name
    try:
        config = json.loads((path / "config.json").read_text())
        block = config.get("quantization") or config.get("quantization_config")
        bits = block["bits"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return name
    return " ".join(words[:-1]) if str(bits) == words[-1] else name


def _family_of(
    model_id: str, config_model_type: str | None, card_developer: str | None = None
) -> tuple[str | None, str | None]:
    """The developer and family of a checkpoint.

    ``config.json``'s ``model_type`` names the family, but a converter may export any architecture it likes:
    MiniCPM5-2B ships ``model_type: llama`` and is OpenBMB's model. When the checkpoint's own card names a
    developer that is not the one the architecture's family belongs to, the id's name decides instead.
    """
    mt = (config_model_type or "").lower()
    low = model_id.lower()
    for prefix, developer, family in _FAMILIES:
        if mt.startswith(prefix):
            if card_developer:
                for key, name_dev, name_family in _NAME_FAMILIES:
                    if key in low and name_dev == card_developer:
                        return name_dev, name_family
            return developer, family
    for key, developer, family in _NAME_FAMILIES:
        if key in low:
            return developer, family
    return None, None


def same_name(name: str) -> str:
    """A repository name without its packaging words, case and separators."""
    tokens = re.split(r"[-_. ]+", name.lower())
    return "".join(t for t in tokens if t and not _PACKAGING.match(t))


def plain_name(name: str) -> str:
    """A repository name without its packaging words, else as written: what to search the Hub for."""
    tokens = [t for t in re.split(r"[-_ ]+", name) if t and not _PACKAGING.match(t)]
    return "-".join(tokens) or name


def developer_name(owner: str) -> str:
    """How a Hub owner is written: "zai-org" is Z.ai; an unknown one as it is."""
    return _HUB_ORGS.get(owner.lower(), owner)


def converts(owner: str) -> bool:
    """Whether a Hub owner is known to repack other people's models."""
    return owner.lower() in _PORTERS


def makes_models(owner: str) -> bool:
    """Whether a Hub owner is an organisation this table knows as a maker of models, not of conversions."""
    return owner.lower() in _HUB_ORGS


def _card_candidates(model_path: str | Path) -> list[tuple[str, str]]:
    """The developer a checkpoint's own README names, with where that fact came from.

    Reads the model card's ``base_model`` owner(s), then the Hugging Face links in the text (a conversion says
    "converted from hexgrad/Kokoro-82M"), skipping re-hosters like mlx-community. The first owner in the table of
    known organisations wins; an owner not in the table is returned as written only when nothing else knows it. A link
    to a repository of the checkpoint's own name comes before every other link, wherever in the card it stands.
    Returns (developer, "base_model" | "own_link" | "hf_link") or (None, None).
    """
    try:
        text = (Path(model_path) / "README.md").read_text(
            encoding="utf-8", errors="ignore"
        )[:200_000]
    except OSError:
        return []
    front = re.match(r"^---\n(.*?)\n---", text, re.DOTALL)
    candidates: list[tuple[str, str]] = []
    if front:
        m = _BASE_MODEL.search(front.group(1))
        if m:
            for org in re.findall(r"([\w.-]+)/[\w.-]+", m.group(1)):
                candidates.append((org, "base_model"))
    own = same_name(Path(model_path).name)
    links = _HUB_LINK.findall(text)
    # "RadixArk-Qwen4-35B-A3B-Dflash2": some folders carry the owner's name before the repository's
    candidates += [
        (org, "own_link")
        for org, repo in links
        if own in (same_name(repo), same_name(f"{org}-{repo}"))
    ]
    candidates += [(org, "hf_link") for org, _repo in _HUB_LINK.findall(text[:6000])]
    candidates = [(o, src) for o, src in candidates if o.lower() not in _PORTERS]
    return candidates


def linked_repositories(model_path: str | Path) -> list[str]:
    """Repositories of the checkpoint's own name that its README links to, e.g. ``openbmb/MiniCPM-o-5_5``."""
    try:
        text = (Path(model_path) / "README.md").read_text(
            encoding="utf-8", errors="ignore"
        )[:200_000]
    except OSError:
        return []
    own = same_name(Path(model_path).name)
    return [
        f"{org}/{repo}"
        for org, repo in dict.fromkeys(_HUB_LINK.findall(text))
        if own in (same_name(repo), same_name(f"{org}-{repo}"))
    ]


def developer_from_card(model_path: str | Path) -> tuple[str | None, str | None]:
    """Return the display developer and its source from a checkpoint card."""
    candidates = _card_candidates(model_path)
    for org, src in candidates:
        if org.lower() in _HUB_ORGS:
            return _HUB_ORGS[org.lower()], src
    return (candidates[0][0], candidates[0][1]) if candidates else (None, None)


def developer_hf_owner(
    model_id: str, model_path: str | Path | None = None
) -> str | None:
    """Return the original checkpoint owner's Hub name, never a conversion host."""
    candidates = _card_candidates(model_path) if model_path else []
    # Base model is authoritative; other card links may be unrelated references.
    for owner, source in candidates:
        if source in ("base_model", "own_link"):
            return owner
    parts = model_id.split("/")
    if len(parts) == 2 and parts[0].lower() not in _PORTERS:
        return parts[0]
    return None


_OWNER_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")


def _owner_of_developer(developer: str | None) -> str | None:
    """The Hub organisation of a developer name: the table's own key when it has one (Z.ai -> zai-org), else
    the name itself when it is a valid Hub name. The icon route asks the Hub and caches a miss, so a wrong
    guess costs one request and a neutral tile."""
    if not developer:
        return None
    for org, shown in _HUB_ORGS.items():
        if shown == developer:
            return org
    return developer if _OWNER_NAME.match(developer) else None


def _picture_name(path: Path) -> str | None:
    """What the maker calls a picture model whose folder is named after its repository or its family: packaging words
    cannot give "FLUX.2 klein 4B", and a repository of several sizes does not say which one its files hold. A folder
    renamed by its owner keeps its own name."""
    from .arch.formats.picture_families import family_for_path

    try:
        family = family_for_path(path)
    except (OSError, ValueError):
        return None
    if family is None or family.title not in _PICTURE_NAMES:
        return None
    known = (family.key, family.title, family.repository.rsplit("/", 1)[-1])
    if same_name(path.name) not in {same_name(k) for k in known}:
        return None
    return _PICTURE_NAMES[family.title]


def identity(
    model_id: str,
    config_model_type: str | None = None,
    model_path: str | Path | None = None,
) -> dict[str, str | None]:
    """``{"display_name", "developer", "family_name"}`` for a model id, catalog override first."""
    model_id = str(model_id)
    name = derive_display_name(model_id)
    card_dev, _src = developer_from_card(model_path) if model_path else (None, None)
    developer, family = _family_of(model_id, config_model_type, card_dev)
    # The organisation the card names (base_model owner, else a conversion link) is the developer: a fine-tune
    # of a Qwen architecture by another org is that org's model, whatever its model_type says.
    if card_dev:
        developer = card_dev
    # A folder that begins with an organisation's own name is that organisation's, whatever model it was made from: a
    # drafter's base_model is the model it drafts for.
    if model_path:
        name = _picture_name(Path(model_path)) or _without_width(name, Path(model_path))
    head = model_id.rsplit("/", 1)[-1].lower().split("-")[0]
    if head in _HUB_ORGS and f"{head}-" in model_id.lower():
        developer = _HUB_ORGS[head]
    override = _catalog().get(model_id.lower()) or (
        _catalog().get(Path(model_path).name.lower()) if model_path else None
    )
    if override:
        name = override.get("display_name", name)
        developer = override.get("developer", developer)
        family = override.get("family", family)
    return {
        "display_name": name,
        "developer": developer,
        "family_name": family,
        "developer_hf_owner": developer_hf_owner(model_id, model_path)
        or _owner_of_developer(developer),
    }
