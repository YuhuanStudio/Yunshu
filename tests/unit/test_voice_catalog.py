"""What is said of each voice of a speech model, the list route, and the spoken preview."""

from __future__ import annotations

import io
import json
import re
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from yunshu_engine import voice_catalog
from yunshu_engine.tts_engine import TTSEngine, list_voices
from yunshu_engine.voice_catalog import facts_table, family_of, voices_of
from yunshu_engine.voice_pitch import median_pitch, pitch_band
from yunshu_gateway.files_store import file_access
from yunshu_gateway.main import create_app
from yunshu_gateway.realtime.session import RealtimeSession
from yunshu_gateway.routers import voice_preview, voices

MODELS = Path("/Volumes/P5Plus/models")


def _folder(tmp_path, name, config, packs=()):
    root = tmp_path / name
    (root / "voices").mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config))
    for pack in packs:
        (root / "voices" / f"{pack}.safetensors").write_bytes(b"")
    return root


def _wav(seconds=0.1, rate=24000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def test_a_kokoro_voice_says_language_gender_and_the_makers_grade(tmp_path):
    root = _folder(
        tmp_path, "Kokoro-x", {"istftnet": True}, ["af_heart", "zf_xiaoni", "af_new"]
    )
    by_id = {v["id"]: v for v in voices_of(root)}
    assert by_id["af_heart"] | {"source": ""} == {
        "id": "af_heart",
        "kind": "builtin",
        "name": "Heart",
        "languages": ["en-US"],
        "gender": "female",
        "grade": "A",
        "source": "",
        **(
            {"pitch": by_id["af_heart"]["pitch"]}
            if "pitch" in by_id["af_heart"]
            else {}
        ),
    }
    assert by_id["zf_xiaoni"]["languages"] == ["zh"]
    assert "nova" not in str(by_id["af_heart"].get("aliases"))
    # a pack the maker's list does not have: its name and nothing read off it
    assert by_id["af_new"] == {"id": "af_new", "kind": "builtin", "name": "New"}


def test_an_openai_name_is_on_the_pack_that_answers_to_it(tmp_path):
    root = _folder(tmp_path, "Kokoro-x", {"istftnet": True}, ["af_alloy"])
    assert voices_of(root)[0]["aliases"] == ["alloy"]


def test_a_model_that_samples_its_speaker_lists_no_voice(tmp_path):
    root = _folder(tmp_path, "fish", {"model_type": "fish_qwen3_omni"})
    assert family_of(root) == "sampled" and voices_of(root) == []
    engine = TTSEngine(str(root))
    assert engine.list_voices() == []
    assert list_voices([engine]) == []


def test_orpheus_has_its_own_voices_and_says_no_gender(tmp_path):
    root = _folder(tmp_path, "orpheus-3b", {"model_type": "llama"})
    listed = voices_of(root)
    assert [v["id"] for v in listed][:3] == ["tara", "leah", "jess"]
    assert all("gender" not in v for v in listed)


def test_a_reference_voice_is_named_by_its_language_and_alloy_stands_for_the_first(
    tmp_path,
):
    root = _folder(
        tmp_path,
        "o",
        {"yunshu_speech": {"voices": {"zh": "a", "en": "b"}, "reference_voices": {}}},
    )
    en, zh = voices_of(root)
    assert en["aliases"] == ["alloy"] and "aliases" not in zh
    assert en["languages"] == ["en"] and zh["languages"] == ["zh"]
    assert "gender" not in en  # no recording, nothing to measure


@pytest.mark.parametrize(
    ("hz", "gender"), [(100, "male"), (165, None), (240, "female")]
)
def test_a_recording_says_the_gender_only_when_its_pitch_leaves_no_doubt(
    tmp_path, monkeypatch, hz, gender
):
    root = _folder(
        tmp_path,
        "o",
        {
            "yunshu_speech": {
                "voices": {"zh": "a"},
                "reference_voices": {"zh": "zh.wav"},
            }
        },
    )
    (root / "zh.wav").write_bytes(_wav())
    monkeypatch.setattr(voice_catalog, "_recorded_pitch", lambda *_a: hz)
    assert voices_of(root)[0].get("gender") == gender


def test_pitch_is_the_fundamental_of_the_sound():
    rate = 24000
    t = np.arange(rate * 2) / rate
    for hz in (100, 170, 260):
        sound = sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3))
        assert median_pitch(sound, rate) == pytest.approx(hz, rel=0.02)
    assert [pitch_band(h) for h in (100, 170, 260)] == ["low", "medium", "high"]
    assert median_pitch(np.zeros(rate), rate) is None


def test_every_kokoro_fact_is_the_makers():
    sheet = MODELS / "Kokoro-82M-bf16" / "VOICES.md"
    if not sheet.is_file():
        pytest.skip(f"{sheet} not available")
    rows = {}
    for line in sheet.read_text(encoding="utf-8").splitlines():
        cells = [
            c.strip().replace("*", "").replace("\\", "")
            for c in line.strip("|").split("|")
        ]
        if re.fullmatch(r"[a-z]{2}_[a-z]+", cells[0]):
            rows[cells[0]] = cells
    known = facts_table()["kokoro"]["voices"]
    assert set(rows) == set(known)
    for name, cells in rows.items():
        assert known[name].get("gender") == (
            "female" if "🚺" in cells[1] else "male"
        ), name
        grade = cells[4] if len(cells) > 5 else ""
        assert known[name].get("grade", "") == grade, name


def test_every_voice_of_every_speech_model_on_disk_says_its_language():
    """Or the model is on this list, with the reason."""
    no_language = {
        "design": "a preset is a description given to the model, which speaks any of its languages",
    }
    if not MODELS.is_dir():
        pytest.skip("no models directory")
    folders = [*MODELS.iterdir(), *(MODELS / "mlx-community").glob("*")]
    missing = []
    for folder in folders:
        family = family_of(folder) if folder.is_dir() else None
        if family is None or family in no_language:
            continue
        for voice in voices_of(folder):
            if not (voice.get("languages") or voice.get("speaks")):
                missing.append(f"{folder.name}: {voice['id']}")
    assert not missing


# ── the routes ──


class Speaking(TTSEngine):
    def __init__(self, path):
        super().__init__(str(path))
        self.said: list[dict] = []

    is_loaded = True

    async def synthesize(self, cancel_event=None, **kw):
        self.said.append(kw)
        return _wav()


class Manager:
    def __init__(self, path, loaded=True, fit=None):
        self.entry = SimpleNamespace(
            model_id="kokoro", model_path=str(path), is_loaded=loaded, engine=None
        )
        self.engine = Speaking(path)
        self.fit = fit or {"verdict": "fits", "would_evict": [], "needed_bytes": 1}
        self.loads = 0

    def resolve_model_id(self, name):
        return name if name == "kokoro" else None

    def get_entry(self, name):
        return self.entry if name == "kokoro" else None

    def list_entries(self):
        return []

    def fit_check(self, name):
        return self.fit

    async def get_engine(self, name, *_a):
        self.loads += 1
        return self.engine


@pytest.fixture
def served(monkeypatch, tmp_path):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "home"))
    root = _folder(tmp_path, "Kokoro-x", {"istftnet": True}, ["af_heart", "zf_xiaoni"])

    def make(**kw):
        voice_preview.clear_cache()
        app = create_app()
        manager = Manager(root, **kw)
        app.state.registry = SimpleNamespace(
            model_manager=manager, get_engine=lambda: None
        )
        return TestClient(app), manager

    return make


def _preview(client, **more):
    body = {"model": "kokoro", "voice": "af_heart", "language": "en-US", **more}
    return client.post("/v1/audio/voices/preview", json=body)


def test_the_list_of_a_named_model_needs_no_load(served):
    client, manager = served(loaded=False)
    data = client.get("/v1/audio/voices", params={"model": "kokoro"}).json()["data"]
    assert [(v["id"], v["object"]) for v in data] == [
        ("af_heart", "voice"),
        ("zf_xiaoni", "voice"),
    ]
    assert data[0]["model"] == "kokoro" and data[0]["preview"] is True
    assert manager.loads == 0
    assert client.get("/v1/audio/voices", params={"model": "nope"}).status_code == 404


def test_the_second_preview_is_the_first_one_kept(served):
    client, manager = served()
    first, second = _preview(client), _preview(client)
    assert first.status_code == 200 and first.content[:4] == b"RIFF"
    assert first.headers["x-yunshu-preview"] == "made"
    assert second.headers["x-yunshu-preview"] == "cached"
    assert second.content == first.content and len(manager.engine.said) == 1
    assert manager.engine.said[0]["voice"] == "af_heart"


def test_the_sentence_is_in_the_language_asked_for(served):
    client, manager = served()
    _preview(client, voice="zf_xiaoni", language="zh-TW")
    assert manager.engine.said[0]["text"] == voice_preview.SENTENCES["zh-TW"]
    assert voice_preview.sentence_language("pt-BR") == "pt"
    assert voice_preview.sentence_language("xx") == "en"


@pytest.mark.parametrize(
    "fit",
    [
        {"verdict": "tight", "would_evict": ["chat"], "needed_bytes": 1},
        {"verdict": "fits", "would_evict": [], "needed_bytes": 3 * 1024**3},
    ],
)
def test_a_big_model_or_one_that_pushes_another_out_is_asked_first(served, fit):
    client, manager = served(loaded=False, fit=fit)
    r = _preview(client)
    assert r.status_code == 409 and manager.loads == 0
    assert r.json()["error"]["code"] == "preview_needs_load"
    assert r.json()["error"]["x_yunshu"]["would_unload"] == fit["would_evict"]
    assert _preview(client, load=True).status_code == 200 and manager.loads == 1


def test_a_small_model_that_fits_is_loaded_without_asking(served):
    client, manager = served(loaded=False)
    assert _preview(client).status_code == 200 and manager.loads == 1


def test_a_live_talk_goes_first_but_a_kept_sample_still_plays(served, monkeypatch):
    client, manager = served()
    assert _preview(client).status_code == 200
    monkeypatch.setattr(RealtimeSession, "live_talks", 1)
    assert _preview(client).status_code == 200
    r = _preview(client, voice="zf_xiaoni")
    assert r.status_code == 409 and r.json()["error"]["code"] == "live_talk_running"
    assert len(manager.engine.said) == 1


def test_wrong_input_is_named(served):
    client, _ = served()
    assert _preview(client, voice="nobody").status_code == 400
    assert _preview(client, model="nope").status_code == 404
    assert _preview(client, voice="voice_gone").status_code == 404
    assert _preview(client, text="say this").status_code in (400, 422)


def test_a_saved_voice_of_another_key_is_not_played(served, monkeypatch):
    client, manager = served()
    monkeypatch.setattr(
        voice_preview, "file_access_for", lambda _r: file_access("me", False)
    )
    consent = voices.put_record(
        b"RIFF", {"object": "audio.voice_consent", "name": "me"}, owner="someone-else"
    )
    record = voices.put_record(
        b"RIFF",
        {"object": "audio.voice", "name": "me", "_consent": consent["id"]},
        owner="someone-else",
    )
    r = _preview(client, voice=record["id"])
    assert r.status_code == 404 and not manager.engine.said


def test_what_a_preset_tells_the_model_is_what_the_list_says():
    from yunshu_gateway.routers.audio import _speech_instruct

    request = SimpleNamespace(instruct=None, voice="chelsie")
    said = _speech_instruct(request, SimpleNamespace())
    assert said == voice_catalog.PRESET_DESCRIPTIONS["chelsie"]


def test_what_the_load_itself_would_push_out_is_asked_too(served):
    """The dry run knows the residency budget only; what is free on the Mac is judged by the load."""
    client, manager = served(loaded=False)

    async def refuses(name, *_a):
        from yunshu_engine.model_manager import WouldUnloadError

        raise WouldUnloadError(name, ["chat"])

    manager.get_engine = refuses
    r = _preview(client)
    assert r.status_code == 409 and r.json()["error"]["code"] == "preview_needs_load"
    assert r.json()["error"]["x_yunshu"]["would_unload"] == ["chat"]


def test_two_samples_asked_at_once_are_made_one_after_the_other(served):
    import asyncio

    import httpx

    client, manager = served()
    state = {"now": 0, "most": 0}

    async def slow(cancel_event=None, **kw):
        state["now"] += 1
        state["most"] = max(state["most"], state["now"])
        await asyncio.sleep(0.05)
        state["now"] -= 1
        return _wav()

    manager.engine.synthesize = slow

    async def both():
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as c:
            return await asyncio.gather(
                *(
                    c.post(
                        "/v1/audio/voices/preview",
                        json={"model": "kokoro", "voice": v},
                    )
                    for v in ("af_heart", "zf_xiaoni")
                )
            )

    assert [r.status_code for r in asyncio.run(both())] == [200, 200]
    assert state["most"] == 1


def test_an_openai_name_is_played_as_the_voice_that_answers_to_it(served, tmp_path):
    client, manager = served()
    (Path(manager.entry.model_path) / "voices" / "af_alloy.safetensors").write_bytes(
        b""
    )
    assert _preview(client, voice="alloy").status_code == 200
    assert manager.engine.said[-1]["voice"] == "alloy"
