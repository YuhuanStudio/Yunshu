import json

import pytest

from yunshu_verify.session import resolve_model_dir


def _ckpt(d, shards=("a.safetensors",), size=100, total=100, write_index=True):
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    for f in shards:
        (d / f).write_bytes(b"x" * size)
    if write_index:
        (d / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {"total_size": total}, "weight_map": {"w": shards[0]}}
            )
        )
    return d


ENTRY = {"id": "m", "dir": "M"}


def test_a_complete_copy_resolves(tmp_path):
    _ckpt(tmp_path / "M")
    assert resolve_model_dir(ENTRY, [tmp_path]) == tmp_path / "M"


def test_a_streamed_only_copy_never_satisfies_a_resident_entry(tmp_path):
    stripped = tmp_path / "s"
    _ckpt(
        stripped / "M", size=10, total=100
    )  # shards hold a tenth of what the index says
    with pytest.raises(FileNotFoundError, match="streamed-only or incomplete"):
        resolve_model_dir(ENTRY, [stripped])
    marked = tmp_path / "k"
    _ckpt(marked / "M")
    (marked / "M" / "streamed-only").write_text("")
    with pytest.raises(FileNotFoundError, match="marked streamed-only"):
        resolve_model_dir(ENTRY, [marked])
    missing = tmp_path / "x"
    _ckpt(missing / "M")
    (missing / "M" / "a.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="absent"):
        resolve_model_dir(ENTRY, [missing])


def test_a_later_complete_dir_wins_over_an_earlier_streamed_copy(tmp_path):
    _ckpt(tmp_path / "s" / "M", size=10, total=100)
    _ckpt(tmp_path / "full" / "M")
    assert (
        resolve_model_dir(ENTRY, [tmp_path / "s", tmp_path / "full"])
        == tmp_path / "full" / "M"
    )


def test_a_cells_non_setting_env_goes_to_the_process_not_to_set(tmp_path):
    from yunshu_verify.target import Server

    srv = Server(tmp_path, {"YUNSHU_X": "1", "HF_HUB_OFFLINE": "0"}, tmp_path / "s.log")
    assert "YUNSHU_X=1" in srv._command() and not any(
        "HF_HUB" in a for a in srv._command()
    )
    assert srv._proc_env["HF_HUB_OFFLINE"] == "0"


def test_a_log_expectation_reads_the_server_log_not_the_body():
    from yunshu_verify import expect as ex

    exp = {"log": True, "contains": "expert streaming"}
    ex.validate(exp, "t")
    assert ex.check(exp, 200, {}, {}, "x expert streaming: 4 layers y") is None
    assert ex.check(exp, 200, {}, {}, "nothing") is not None


def test_the_wav_operator_judges_rate_length_and_peak():
    from yunshu_verify import expect as ex
    from yunshu_verify.executors import binary

    want = {"rate_gte": 16000, "seconds_between": [1, 3], "peak_gte": 0.01}
    tone = binary.build(
        {"kind": "wav", "seconds": 2, "rate": 16000, "freq": 440, "amp": 0.3}
    )
    silent = binary.build({"kind": "wav", "seconds": 2, "rate": 16000, "silent": True})
    short = binary.build(
        {"kind": "wav", "seconds": 0.5, "rate": 16000, "freq": 440, "amp": 0.3}
    )
    slow = binary.build(
        {"kind": "wav", "seconds": 2, "rate": 8000, "freq": 440, "amp": 0.3}
    )
    exp = {"bytes": True, "wav": want}
    ex.validate(exp, "t")
    assert ex.check(exp, 200, {}, {}, "", tone) is None
    for bad in (silent, short, slow, b"not a wav"):
        assert ex.check(exp, 200, {}, {}, "", bad) is not None


def test_a_json_body_inlines_a_generated_fixture():
    from yunshu_verify.executors import http_case as h

    b64 = h._sub("${speech_b64:red}", {})
    uri = h._sub({"u": "${speech_uri:red}", "i": "${png_uri:255,0,0}"}, {})
    assert b64.startswith("UklGR") and uri["u"].startswith(
        "data:audio/wav;base64,UklGR"
    )
    assert uri["i"].startswith("data:image/png;base64,iVBOR")


def test_multi_key_is_stripped_from_the_server_env():
    from yunshu_verify.session import MULTI_KEY, split_multi

    env, extra = split_multi((("YUNSHU_X", "1"), (MULTI_KEY, "a,b")))
    assert env == {"YUNSHU_X": "1"} and extra == ["a", "b"]
    assert split_multi(()) == ({}, [])


def test_build_models_dir_links_primary_and_extras(tmp_path, monkeypatch):
    from yunshu_verify import session

    _ckpt(tmp_path / "ck" / "P")
    _ckpt(tmp_path / "ck" / "Q")
    rows = {"p": {"id": "p", "dir": "P"}, "q": {"id": "q", "dir": "Q"}}
    monkeypatch.setattr(session, "catalog_entry", lambda i: rows[i])
    root, links = session.build_models_dir(
        rows["p"], ["q", "p"], [tmp_path / "ck"], tmp_path / "m"
    )
    assert sorted(links) == ["P", "Q"]
    assert (root / "Q").resolve() == (tmp_path / "ck" / "Q").resolve()
    assert (root / "P" / "config.json").exists()


def test_server_serves_models_dir_in_multi_mode(tmp_path):
    from yunshu_verify import target

    s = target.Server.__new__(target.Server)
    s._argv, s._python, s._env, s.port = None, None, {}, 1
    s.model_dir, s._models_dir = tmp_path / "P", tmp_path / "m"
    cmd = s._command()
    assert "--models-dir" in cmd and str(tmp_path / "P") not in cmd
    s._models_dir = None
    cmd = s._command()
    assert "--models-dir" not in cmd and str(tmp_path / "P") in cmd
