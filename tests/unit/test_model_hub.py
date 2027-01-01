"""Which Hub repository a folder is, who made the copy and what it was made from. The Hub is a dictionary here: nothing
goes to the network."""

from __future__ import annotations

import json
import os
import struct
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from yunshu_engine.model_card import ModelCard
from yunshu_gateway import model_cards, model_hub
from yunshu_gateway.public_fetch import RefusedError, TooLargeError
from yunshu_gateway.routers import admin_models


@pytest.fixture(autouse=True)
def _own_state(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    model_hub._held.clear()
    model_hub._answers.clear()


class Hub:
    """``fetch`` over ``{repo: api answer}`` and ``{repo: README}``; every address asked is kept."""

    def __init__(self, repos=None, readmes=None, fail=None):
        self.repos, self.readmes = repos or {}, readmes or {}
        self.fail, self.asked = fail, []

    def __call__(self, url, limit):
        self.asked.append(unquote(url))
        if self.fail:
            raise self.fail
        u = urlsplit(url)
        if u.path == "/api/models":
            word = parse_qs(u.query)["search"][0].lower()
            found = [{"id": r} for r in self.repos if word in r.lower()]
            return json.dumps(found).encode(), "application/json"
        if u.path.startswith("/api/models/"):
            repo = unquote(u.path.removeprefix("/api/models/"))
            if repo in self.repos:
                return json.dumps(self.repos[repo]).encode(), "application/json"
        elif u.path.endswith("/raw/main/README.md"):
            repo = unquote(u.path.removesuffix("/raw/main/README.md").lstrip("/"))
            if repo in self.readmes:
                return self.readmes[repo].encode(), "text/plain"
        raise RefusedError(404)


def info(repo, sizes=None, *, params=None, card=None, tags=None, config=None):
    return {
        "id": repo,
        "author": repo.split("/")[0],
        "createdAt": "2026-03-04T00:00:00.000Z",
        "lastModified": "2026-03-05T00:00:00.000Z",
        "siblings": [{"rfilename": n, "size": s} for n, s in (sizes or {}).items()],
        "safetensors": {"total": params} if params else None,
        "cardData": card or {},
        "tags": tags or [],
        "config": config or {},
    }


def folder(root, name, sizes=None, *, readme=None, config=None, bits=None):
    """A checkpoint folder; ``bits`` writes a packed weight's header, so its sizes are those of the header file."""
    path = root / name
    path.mkdir(parents=True)
    if bits:
        head = {
            "a.weight": {
                "dtype": "U32",
                "shape": [2, 64 * bits // 32],
                "data_offsets": [0, 4],
            },
            "a.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [4, 8]},
        }
        raw = json.dumps(head).encode()
        (path / "model.safetensors").write_bytes(
            struct.pack("<Q", len(raw)) + raw + b"\0" * 8
        )
    for n, size in (sizes or {}).items():
        (path / n).write_bytes(b"\0" * size)
    if config is not None:
        (path / "config.json").write_text(json.dumps(config))
    if readme is not None:
        (path / "README.md").write_text(readme)
    return path


SIZES = {"model-00001.safetensors": 11, "model-00002.safetensors": 13}
ORIGINAL = "Qwen/Qwen3-8B"
INTRO = "# Qwen3\n\nQwen3-8B is the latest large language model in the Qwen series, built for long work.\n"


def family(**more):
    """An original with a licence, languages and an introduction."""
    repos = {
        ORIGINAL: info(
            ORIGINAL,
            {"w.safetensors": 99},
            params=8000,
            card={"license": "apache-2.0", "language": ["en", "zh"]},
        ),
        **more,
    }
    return Hub(repos, {ORIGINAL: INTRO})


def test_a_repository_is_claimed_by_the_sizes_of_its_weights(tmp_path):
    path = folder(tmp_path / "mlx-community", "Qwen3-8B-4bit", SIZES, bits=None)
    repo = "mlx-community/Qwen3-8B-4bit"
    hub = family(
        **{
            repo: info(
                repo,
                SIZES,
                params=8000,
                tags=[f"base_model:quantized:{ORIGINAL}"],
                config={"quantization_config": {"quant_method": "gptq"}},
            )
        }
    )
    got = model_hub.ask(repo, path, hub)
    assert got["repository"]["repo"] == repo
    assert got["repository"]["match"] == "files"
    assert got["upstream"]["repo"] == ORIGINAL
    assert got["upstream"]["license"] == "apache-2.0"
    assert got["upstream"]["languages"] == ["en", "zh"]
    assert got["upstream"]["description"].startswith("Qwen3-8B is the latest")
    assert got["build"]["by"] == "mlx-community"
    assert got["build"]["method"] == "GPTQ"


def test_the_folder_of_a_download_counts_when_its_revision_is_older(tmp_path):
    path = folder(tmp_path / "Qwen", "Qwen3-8B", SIZES)
    got = model_hub.ask(ORIGINAL, path, family())
    assert got["repository"]["match"] == "folder"
    assert got["build"] is None


def test_the_download_cache_counts_and_is_searched_by_the_repositorys_name(tmp_path):
    path = folder(
        tmp_path / "models--mlx-community--Qwen3-8B-4bit" / "snapshots", "0a1b", SIZES
    )
    assert model_hub.folder_name(path) == "Qwen3-8B-4bit"
    repo = "mlx-community/Qwen3-8B-4bit"
    hub = family(**{repo: info(repo, {"model.safetensors": 1})})
    got = model_hub.ask(repo, path, hub)
    assert got["repository"]["match"] == "folder"
    assert got["upstream"]["repo"] == ORIGINAL


def test_a_name_that_is_equal_with_other_sizes_is_not_claimed(tmp_path):
    path = folder(tmp_path / "mine", "Qwen3-8B-4bit", SIZES, bits=4)
    repo = "mlx-community/Qwen3-8B-4bit"
    hub = family(**{repo: info(repo, {"model-00001.safetensors": 12})})
    got = model_hub.ask("mine/Qwen3-8B-4bit", path, hub)
    assert got["repository"] is None
    assert got["upstream"]["repo"] == ORIGINAL  # searched for by the name
    assert got["build"]["kind"] == "quantized"
    assert got["build"]["date"] is None


def test_a_conversion_reaches_an_original_of_another_name(tmp_path):
    path = folder(tmp_path / "x", "Qwen2.5-7B-Instruct-4bit", SIZES)
    repo = "mlx-community/Qwen2.5-7B-Instruct-4bit"
    base = "Qwen/Qwen2.5-7B"
    hub = Hub(
        {
            repo: info(repo, SIZES, tags=[f"base_model:quantized:{base}"]),
            base: info(base),
        }
    )
    assert model_hub.ask(repo, path, hub)["upstream"]["repo"] == base


def test_a_copy_the_hub_calls_a_finetune_still_leads_to_its_base(tmp_path):
    path = folder(tmp_path / "mlx-community", "Qwen3-8B-Typed-MXFP4", SIZES)
    repo = "mlx-community/Qwen3-8B-Typed-MXFP4"
    base = "Qwen/Qwen3-9Z"
    hub = Hub(
        {
            repo: info(repo, SIZES, tags=["quantized", f"base_model:finetune:{base}"]),
            base: info(base),
        }
    )
    assert model_hub.ask(repo, path, hub)["upstream"]["repo"] == base


def test_the_cards_converted_from_line_leads_up(tmp_path):
    path = folder(tmp_path / "mlx-community", "Qwen3-8B-4bit", SIZES)
    repo = "mlx-community/Qwen3-8B-4bit"
    hub = family(**{repo: info(repo, SIZES)})
    hub.readmes[repo] = f"This model was converted from {ORIGINAL} with a tool."
    assert model_hub.ask(repo, path, hub, search=False)["upstream"]["repo"] == ORIGINAL


def test_a_drafters_base_model_is_not_its_original(tmp_path):
    repo = "z-lab/Qwen3-8B-DFlash"
    path = folder(
        tmp_path / "z-lab",
        "Qwen3-8B-DFlash",
        SIZES,
        config={"architectures": ["DFlashDraftModel"]},
        readme=f"---\nbase_model: {ORIGINAL}\n---\n",
    )
    assert ORIGINAL not in model_hub.candidates(repo, path)
    hub = family(**{repo: info(repo, SIZES, tags=[f"base_model:finetune:{ORIGINAL}"])})
    got = model_hub.ask(repo, path, hub)
    assert got["upstream"]["repo"] == repo


@pytest.mark.parametrize(
    "card,tool",
    [
        ("Converted with mlx-vlm version **0.4.3**.", ("mlx-vlm", "0.4.3")),
        ("Quantized with oQ (oMLX v0.6.1).", ("oMLX oQ", "0.6.1")),
        ("Made by mflux 0.9.6", ("mflux", "0.9.6")),
        ("Made with mlx-lm. Scores 12.5 on a test.", ("mlx-lm", None)),
        ("An oQ4e build of 3.5 GB.", ("oMLX oQ", None)),
        ("A model.", None),
    ],
)
def test_the_tool_and_its_version_are_what_the_card_says(card, tool):
    got = model_hub.quantization_tool(card)
    assert got == (None if tool is None else {"name": tool[0], "version": tool[1]})


def test_a_missing_repository_is_an_answer_and_a_silent_hub_is_not(tmp_path):
    assert model_hub._ask("https://huggingface.co/x", 9, Hub()) is None
    assert (
        model_hub._ask("https://huggingface.co/x", 9, Hub(fail=TooLargeError())) is None
    )
    for failure in (
        RefusedError(429),
        RefusedError(503),
        OSError("no network"),
        ValueError("non-public address"),
    ):
        with pytest.raises(model_hub.UnreachableError):
            model_hub._ask("https://huggingface.co/x", 9, Hub(fail=failure))


def test_a_silent_hub_writes_nothing_and_keeps_the_old_record(tmp_path):
    path = folder(tmp_path / "Qwen", "Qwen3-8B", SIZES)
    with pytest.raises(model_hub.UnreachableError):
        model_hub.lookup(ORIGINAL, path, Hub(fail=RefusedError(429)))
    assert model_hub.cached(path) is None
    first = model_hub.lookup(ORIGINAL, path, family())
    old = {**first, "asked": 0}
    model_hub._file(path).write_text(json.dumps(old))
    model_hub._held.clear()
    model_hub._answers.clear()
    with pytest.raises(model_hub.UnreachableError):
        model_hub.lookup(ORIGINAL, path, Hub(fail=OSError()))
    assert model_hub.cached(path) == old


def test_a_known_answer_is_kept_for_a_month_and_an_unknown_one_for_a_day():
    now = time.time()
    day = 86400
    assert not model_hub._stale({"asked": now - 29 * day, "upstream": {"a": 1}})
    assert model_hub._stale({"asked": now - 31 * day, "upstream": {"a": 1}})
    assert not model_hub._stale({"asked": now - day / 2, "upstream": None})
    assert model_hub._stale({"asked": now - 2 * day, "upstream": None})
    assert model_hub._stale(None)


def test_an_answer_that_no_longer_finds_the_model_keeps_the_old_one(tmp_path):
    path = folder(tmp_path / "Qwen", "Qwen3-8B", SIZES)
    first = model_hub.lookup(ORIGINAL, path, family())
    model_hub._file(path).write_text(json.dumps({**first, "asked": 0}))
    model_hub._held.clear()
    model_hub._answers.clear()
    again = model_hub.lookup(ORIGINAL, path, Hub())
    assert again["upstream"] == first["upstream"]
    assert not model_hub._stale(again)


@pytest.mark.parametrize("switch", ["setting", "offline"])
def test_lookups_that_are_off_ask_nothing_and_add_nothing(
    tmp_path, monkeypatch, switch
):
    path = folder(tmp_path / "Qwen", "Qwen3-8B", SIZES)
    model_hub.lookup(ORIGINAL, path, family())
    if switch == "setting":
        monkeypatch.setenv("YUNSHU_HUB_LOOKUP", "0")
    else:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    hub = Hub()
    assert model_hub.lookup(ORIGINAL, path, hub) is None
    model_hub.warm([(ORIGINAL, path)])
    assert hub.asked == []
    card = model_cards._with_hub(_card(), str(path))
    assert card.description is None


def test_a_private_folder_of_no_known_family_is_never_named_to_the_hub(tmp_path):
    path = folder(tmp_path / "secret-lab", "our-own-thing", SIZES)
    hub = Hub()
    got = model_hub.lookup("secret-lab/our-own-thing", path, hub)
    assert got["upstream"] is None
    assert hub.asked == []


def test_somebody_elses_folder_name_is_not_sent_as_an_owner(tmp_path):
    path = folder(tmp_path / "secret-lab", "Qwen3-8B-mine", SIZES)
    hub = Hub()
    model_hub.lookup("secret-lab/Qwen3-8B-mine", path, hub)
    assert hub.asked
    assert not [u for u in hub.asked if "secret-lab" in u]


def test_a_download_of_no_known_family_is_asked_for_by_its_own_name(tmp_path):
    path = folder(tmp_path / "org", "our-own-thing", SIZES)
    (path / ".cache" / "huggingface").mkdir(parents=True)
    hub = Hub({"org/our-own-thing": info("org/our-own-thing", SIZES)})
    got = model_hub.lookup("org/our-own-thing", path, hub)
    assert got["repository"]["repo"] == "org/our-own-thing"


def test_a_download_kept_under_its_bare_name_is_found_by_it_and_proved_by_its_files(
    tmp_path,
):
    path = folder(tmp_path / "models", "our-own-thing", SIZES)
    (path / ".cache" / "huggingface").mkdir(parents=True)
    hub = Hub({"org/our-own-thing": info("org/our-own-thing", SIZES)})
    got = model_hub.lookup("our-own-thing", path, hub)
    assert got["repository"] == {**got["repository"], "match": "files"}


def test_a_record_of_another_version_is_asked_again(tmp_path):
    path = folder(tmp_path / "Qwen", "Qwen3-8B", SIZES)
    first = model_hub.lookup(ORIGINAL, path, family())
    model_hub._file(path).write_text(
        json.dumps({**first, "version": model_hub.VERSION - 1})
    )
    model_hub._held.clear()
    assert model_hub.cached(path) is None


def test_the_record_is_held_until_the_folder_changes(tmp_path, monkeypatch):
    path = folder(tmp_path / "Qwen", "Qwen3-8B", SIZES)
    model_hub.lookup(ORIGINAL, path, family())
    assert model_hub.cached(path)["upstream"]["repo"] == ORIGINAL
    walks = []
    monkeypatch.setattr(model_hub, "local_weights", lambda p: walks.append(p) or {})
    model_hub.cached(path)
    assert walks == []
    at = path.stat().st_mtime_ns + 1_000_000
    os.utime(path, ns=(at, at))
    assert model_hub.cached(path) is None  # other files, so another record
    assert walks == [path]


def _card(**kw):
    return ModelCard(id="m", display_name="m", kind="chat", **kw)


def test_the_card_takes_the_originals_maker_and_fills_what_it_lacks(tmp_path):
    path = folder(tmp_path / "Qwen", "Qwen3-8B", SIZES)
    model_hub.lookup(ORIGINAL, path, family())
    card = model_cards._with_hub(
        _card(origin={"license": "mit"}, description="Its own."), str(path)
    )
    assert card.developer_hf_owner == "Qwen"
    assert card.description == "Its own."
    assert card.origin == {"license": "mit", "languages": ["en", "zh"]}


def test_a_borrowed_introduction_says_whose_it_is(tmp_path):
    path = folder(tmp_path / "mlx-community", "Qwen3-8B-4bit", SIZES)
    repo = "mlx-community/Qwen3-8B-4bit"
    model_hub.lookup(
        repo,
        path,
        family(**{repo: info(repo, SIZES, tags=[f"base_model:quantized:{ORIGINAL}"])}),
    )
    own = {"base_model": ["Qwen/Qwen3-8B"], "license_link": "LICENSE"}
    card = model_cards._with_hub(_card(origin=own), str(path))
    assert card.origin["description_from"] == ORIGINAL
    # what the checkpoint's own files say beside it stays
    assert card.origin["base_model"] == own["base_model"]


def test_a_copy_cannot_change_the_originals_licence(tmp_path):
    path = folder(tmp_path / "mlx-community", "Qwen3-8B-4bit", SIZES)
    repo = "mlx-community/Qwen3-8B-4bit"
    model_hub.lookup(
        repo,
        path,
        family(**{repo: info(repo, SIZES, tags=[f"base_model:quantized:{ORIGINAL}"])}),
    )
    stale = {"license": "gemma", "license_name": "Old terms", "license_link": "x"}
    card = model_cards._with_hub(_card(origin=stale), str(path))
    assert card.origin["license"] == "apache-2.0"
    assert card.origin["license_name"] is None


def test_a_conversion_that_names_nobody_does_not_become_the_maker(tmp_path):
    path = folder(tmp_path / "x", "Mine-4bit", SIZES, bits=4)
    repo = "mlx-community/Qwen3-9Z-4bit"
    (path / ".cache" / "huggingface").mkdir(parents=True)
    sizes = model_hub.local_weights(path)
    model_hub.lookup(repo, path, Hub({repo: info(repo, sizes)}))
    card = model_cards._with_hub(_card(developer="Alibaba"), str(path))
    assert card.developer == "Alibaba"


def test_the_kept_card_of_a_list_gets_the_facts_too(tmp_path):
    path = folder(tmp_path / "Qwen", "Qwen3-8B", SIZES)
    model_hub.lookup(ORIGINAL, path, family())
    entry = SimpleNamespace(
        model_path=str(path),
        model_id=ORIGINAL,
        is_loaded=False,
        is_loading=False,
        is_pinned=False,
        load_error=None,
        estimated_bytes=1,
        load_time=0,
        engine=None,
    )
    base = _card(developer="?")
    assert model_cards.entry_card(entry, base).developer_hf_owner == "Qwen"
    assert base.developer == "?"  # the kept part is not written to


class _Manager:
    def __init__(self, path):
        self.path = path

    def resolve_model_id(self, name):
        return name if name == ORIGINAL else None

    def get_entry(self, name):
        return SimpleNamespace(model_path=str(self.path)) if name == ORIGINAL else None


def _client(path):
    app = FastAPI()
    app.include_router(admin_models.router, prefix="/v1")
    app.state.registry = SimpleNamespace(model_manager=_Manager(path))
    return TestClient(app)


def test_the_route_answers_known_unknown_and_not_here(tmp_path, monkeypatch):
    path = folder(tmp_path / "Qwen", "Qwen3-8B", SIZES)
    hub = family()
    monkeypatch.setattr("yunshu_gateway.public_fetch.get", hub)
    monkeypatch.setattr(admin_models, "scan_disk", lambda refresh: [])
    client = _client(path)
    got = client.get(f"/v1/yunshu/models/{ORIGINAL}/hub").json()
    assert got["known"] is True
    assert got["upstream"]["repo"] == ORIGINAL
    assert set(got) == {"known", "repository", "build", "finetuned_from", "upstream"}
    assert client.get("/v1/yunshu/models/nobody/hub").status_code == 404

    monkeypatch.setattr(model_hub, "cached", lambda p: None)
    hub.fail = OSError("offline")
    model_hub._answers.clear()
    assert client.get(f"/v1/yunshu/models/{ORIGINAL}/hub").json() == {"known": False}


def test_a_folder_nobody_registered_needs_the_right_to_manage_models(
    tmp_path, monkeypatch
):
    from fastapi import HTTPException

    def only_inference(request, what):
        if what != "can_infer":
            raise HTTPException(403, what)

    monkeypatch.setattr(admin_models, "_check_permission", only_inference)
    monkeypatch.setattr(admin_models, "scan_disk", lambda refresh: [])
    monkeypatch.setattr("yunshu_gateway.public_fetch.get", family())
    client = _client(folder(tmp_path / "Qwen", "Qwen3-8B", SIZES))
    assert client.get(f"/v1/yunshu/models/{ORIGINAL}/hub").status_code == 200
    assert client.get("/v1/yunshu/models/other/hub").status_code == 403


def test_the_route_asks_for_permission(tmp_path, monkeypatch):
    from fastapi import HTTPException

    def refuse(request, what):
        raise HTTPException(403, what)

    monkeypatch.setattr(admin_models, "_check_permission", refuse)
    client = _client(tmp_path)
    got = client.get(f"/v1/yunshu/models/{ORIGINAL}/hub")
    assert got.status_code == 403
    assert got.json()["detail"] == "can_infer"


def test_our_own_models_are_known_and_asked_for(tmp_path):
    from yunshu_engine.model_identity import identity, makes_models

    path = tmp_path / "somewhere" / "Yunmo-Next-1B-Instruct-MLX-bf16"
    path.mkdir(parents=True)
    assert identity(path.name)["developer"] == "YuhuanStudio"
    assert makes_models("yuhuanstudio") and model_hub._searchable(path)


def test_a_model_is_asked_for_again_once_its_family_is_known(tmp_path, monkeypatch):
    path = tmp_path / "models" / "Newfamily-1B"
    path.mkdir(parents=True)
    miss = {"asked": time.time(), "upstream": None, "searched": False}
    monkeypatch.setattr(model_hub, "_searchable", lambda _: False)
    assert not model_hub._stale(miss, path)
    monkeypatch.setattr(model_hub, "_searchable", lambda _: True)
    assert model_hub._stale(miss, path)
    assert not model_hub._stale({**miss, "searched": True}, path)


def test_a_fresh_private_miss_is_revisited_once_when_its_family_becomes_known(
    tmp_path, monkeypatch
):
    path = folder(tmp_path / "private-owner", "Qwen3-8B", SIZES)
    hub = family()
    monkeypatch.setattr(model_hub, "_known_family", lambda _: False)
    miss = model_hub.lookup("private-owner/Qwen3-8B", path, hub)
    assert not miss["searched"] and miss["upstream"] is None
    assert hub.asked == []
    monkeypatch.setattr(model_hub, "_known_family", lambda _: True)
    found = model_hub.lookup("private-owner/Qwen3-8B", path, hub)
    assert found["searched"] and found["upstream"]["repo"] == ORIGINAL
    asked = list(hub.asked)
    assert asked and all("private-owner" not in url for url in asked)
    assert model_hub.lookup("private-owner/Qwen3-8B", path, hub) == found
    assert hub.asked == asked
