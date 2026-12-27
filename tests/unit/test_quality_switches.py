"""CPU evidence: credentials remain comparable and token-budget settings remain visible."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from kldcap import qswitches  # noqa: E402

from yunshu_verify import quality  # noqa: E402


def test_registry_decides_secrecy_and_every_switch_is_present():
    env = {
        "MLX_SOME_TOKEN": "credential",
        "YUNSHU_AUTH_TOKEN": "auth-credential",
        "YUNSHU_MCP_SERVERS": "private-json",
        "YUNSHU_DEFAULT_MAX_TOKENS": "2048",
        "UNRELATED": "ignore",
    }
    got = qswitches.snapshot(env, "random-cache-salt")
    assert set(got) == set(env) - {"UNRELATED"}
    assert got["YUNSHU_DEFAULT_MAX_TOKENS"] == "2048"
    for name in ("MLX_SOME_TOKEN", "YUNSHU_AUTH_TOKEN", "YUNSHU_MCP_SERVERS"):
        assert got[name]["set"] is True
        assert env[name] not in json.dumps(got)
        assert qswitches.matches(name, env[name], got[name], "random-cache-salt")
        assert not qswitches.matches(name, "changed", got[name], "random-cache-salt")
    assert qswitches.snapshot(env, "another-salt") != got
    assert qswitches.display("MLX_SOME_TOKEN", "legacy-plaintext") == "<set>"


def test_salt_is_persistent_and_private(tmp_path):
    first = qswitches.salt(tmp_path)
    assert len(first) == 64 and qswitches.salt(tmp_path) == first
    assert (tmp_path / "_switch_salt").stat().st_mode & 0o777 == 0o600


def test_secret_differences_and_presence_are_compared_without_echoing_values(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(quality, "ROOT", tmp_path)
    monkeypatch.setattr(qswitches, "salt", lambda _: "shared-salt")
    monkeypatch.setattr(quality.ArmSpec, "key", lambda self, ctx: self.name)
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)

    def capture(name, value=None, asked=None):
        d = tmp_path / name / "A"
        d.mkdir(parents=True)
        (d / "_done.A.0of1.json").write_text("{}")
        env = {} if value is None else {"MLX_SOME_TOKEN": value}
        (d / "_env.json").write_text(json.dumps(qswitches.snapshot(env, "shared-salt")))
        return quality.ArmSpec(name, SimpleNamespace(key=name), env=asked or {})

    base = capture("base", "credential")
    assert quality.other_conditions(base, capture("same", "credential"), ctx) == []
    for cand in (capture("changed", "another"), capture("unset")):
        why = quality.other_conditions(base, cand, ctx)
        assert why and "MLX_SOME_TOKEN" in why[0]
        assert "credential" not in str(why) and "another" not in str(why)
    asked = {"MLX_SOME_TOKEN": "another"}
    assert quality.other_conditions(base, capture("asked", "another", asked), ctx) == []
    why = quality.other_conditions(base, capture("missing", asked=asked), ctx)
    assert "was asked for" in str(why) and "another" not in str(why)


def test_stored_arm_key_keeps_version_two_identity(monkeypatch):
    import hashlib

    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "runtime")
    monkeypatch.setattr(quality.hermetic, "server_env", lambda _: {})
    ctx = quality.Ctx(Path("/model"), "ident", "corpus", None, 1.0)
    arm = quality.ArmSpec("stored", SimpleNamespace(key="stored-arm", python="python"))
    stored_blob = json.dumps(
        ["2", "stored-arm", "ident", "runtime", "base", [], [], "corpus", ctx.plan_sha]
    )
    assert arm.key(ctx) == hashlib.sha256(stored_blob.encode()).hexdigest()[:20]


def test_record_has_hmac_but_no_key_and_extended_secret_names_are_hidden():
    import hashlib
    import hmac

    for name in ("MLX_AUTH", "MLX_PASSWD", "MLX_CREDENTIAL", "MLX_BEARER"):
        got = qswitches.record(name, "4711", "private-salt")
        assert got == {
            "set": True,
            "hmac_sha256": hmac.new(
                b"private-salt", (name + "\0" + "4711").encode(), hashlib.sha256
            ).hexdigest(),
        }
        assert "private-salt" not in json.dumps(got)
        assert "4711" not in json.dumps(got)
        assert not qswitches.matches(name, "4711", got)
        assert not qswitches.matches(name, "4711", got, "wrong-key")
        assert qswitches.matches(name, "4711", got, "private-salt")
