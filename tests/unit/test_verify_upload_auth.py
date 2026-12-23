"""Binary upload fixtures, `bytes` expectations, the `auth` step key and the token session, each with a negative control.

The cells come from python/yunshu_verify/specs/routes_upload_auth.toml and run against a fake app (httpx.MockTransport)
that either enforces what the real route enforces or deliberately does not, so a check that cannot fail is caught here.
"""

from __future__ import annotations

import struct
import sys
import wave
import zlib
from io import BytesIO
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import expect as ex  # noqa: E402
from yunshu_verify import session, target  # noqa: E402
from yunshu_verify.executors import (  # noqa: E402
    Ctx,
    Fail,
    binary,  # noqa: E402
    http_case,
)
from yunshu_verify.spec import load_cells, parse_cell  # noqa: E402

SPEC = ROOT / "python" / "yunshu_verify" / "specs" / "routes_upload_auth.toml"
WAV_1S_16K = 44 + 2 * 16000


def cell_of(cid: str):
    return next(c for c in load_cells(SPEC.parent) if c.id == cid)


def run_cell(cid: str, client: httpx.Client, vars: dict | None = None):
    cell = cell_of(cid)
    base = {
        "model": "fake-model",
        "auth_token": "verify-token-fixture",
    }  # what session.py sets in a token session
    return http_case.run(cell, Ctx(client=client, vars={**base, **(vars or {})}))


def fake(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://fake")


def json_reply(status: int, body: dict) -> httpx.Response:
    return httpx.Response(status, json=body)


def wav_part_is_valid(body: bytes) -> bool:
    """What a strict route checks of a WAV part: RIFF/WAVE magic, and a RIFF size whose bytes are followed by the boundary."""
    i = body.find(b"RIFF")
    if i < 0 or body[i + 8 : i + 12] != b"WAVE":
        return False
    declared = struct.unpack("<I", body[i + 4 : i + 8])[0] + 8
    return body[i + declared : i + declared + 4] == b"\r\n--"


# ── generators ───────────────────────────────────────────────────────────────


def test_wav_fixture_is_a_real_mono_wave_of_the_asked_length():
    data = binary.build(
        {"kind": "wav", "seconds": 1, "rate": 16000, "freq": 440, "amp": 0.3}
    )
    assert len(data) == WAV_1S_16K
    with wave.open(BytesIO(data)) as w:
        assert (
            w.getnchannels(),
            w.getsampwidth(),
            w.getframerate(),
            w.getnframes(),
        ) == (1, 2, 16000, 16000)
        samples = struct.unpack("<16000h", w.readframes(16000))
    assert max(samples) > 1000 and min(samples) < -1000  # a tone, not silence


def test_silent_wav_is_all_zero_samples():
    data = binary.build({"kind": "wav", "seconds": 0.1, "rate": 24000, "silent": True})
    with wave.open(BytesIO(data)) as w:
        assert w.getframerate() == 24000
        assert set(w.readframes(w.getnframes())) == {0}


def test_corrupt_wavs_are_really_broken():
    magic = binary.build(
        {"kind": "wav", "seconds": 1, "rate": 16000, "corrupt": "magic"}
    )
    trunc = binary.build(
        {"kind": "wav", "seconds": 1, "rate": 16000, "corrupt": "truncated"}
    )
    assert magic[:4] != b"RIFF"
    with pytest.raises(wave.Error), wave.open(BytesIO(magic)):
        pass
    declared = struct.unpack("<I", trunc[4:8])[0] + 8
    assert (
        declared == WAV_1S_16K and len(trunc) < declared
    )  # the header promises more data than is there


def test_png_fixture_has_signature_and_the_right_raw_size():
    data = binary.build({"kind": "png", "width": 8, "height": 4, "rgb": [255, 0, 0]})
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    idat_at = data.index(b"IDAT") - 4
    length = struct.unpack(">I", data[idat_at : idat_at + 4])[0]
    raw = zlib.decompress(data[idat_at + 8 : idat_at + 8 + length])
    assert len(raw) == 4 * (1 + 8 * 3)


def test_generator_validation_rejects_malformed_fixtures():
    bad = [
        {"kind": "wav", "corrupt": "bogus"},
        {"kind": "wav", "silent": True, "corrupt": "magic"},
        {"kind": "wav", "seconds": 0},
        {"kind": "wav", "rate": 12345},
        {"kind": "png", "width": 0},
        {"kind": "png", "rgb": [256, 0, 0]},
        {"kind": "bytes", "hex": "abc"},
        {"kind": "bytes", "hex": "zz"},
        {"kind": "mp3"},
        {"kind": "bytes", "hex": "00", "seconds": 1},
    ]
    for gen in bad:
        with pytest.raises(ValueError):
            binary.validate(gen, "t")


def test_a_spec_file_part_needs_exactly_one_of_content_and_gen():
    base = {"method": "POST", "path": "/v1/files", "expect": [{"status": 200}]}
    both = {
        **base,
        "files": {
            "f": {
                "filename": "a",
                "content": "x",
                "gen": {"kind": "bytes", "hex": "00"},
            }
        },
    }
    with pytest.raises(ValueError, match="exactly one"):
        http_case.validate(
            parse_cell(
                "x",
                {
                    "covers": ["route:POST /v1/files"],
                    "level": "L1",
                    "kind": "http_case",
                    "step": [both],
                    "est_s": 1,
                    "target": ["server"],
                },
                "t.toml",
            )
        )


def test_auth_key_must_be_none_or_token():
    st = {
        "method": "GET",
        "path": "/v1/models",
        "auth": "basic",
        "expect": [{"status": 200}],
    }
    with pytest.raises(ValueError, match="auth must be"):
        http_case.validate(
            parse_cell(
                "x",
                {
                    "covers": ["route:GET /v1/models"],
                    "level": "L1",
                    "kind": "http_case",
                    "step": [st],
                    "est_s": 1,
                    "target": ["server"],
                },
                "t.toml",
            )
        )


def test_every_spec_cell_in_the_new_file_validates():
    cells = [
        c
        for c in load_cells(SPEC.parent)
        if c.id
        in {
            "upload_wav_files_roundtrip",
            "upload_png_and_arbitrary_bytes",
            "transcription_refuses_corrupt_wav",
            "transcription_answers_silent_wav",
            "translation_accepts_multipart_wav",
            "voice_enrollment_multipart_wav",
            "models_load_admin_token",
            "console_reload_refused_without_token",
            "token_session_gates_models_listing",
        }
    ]
    assert len(cells) == 9
    for c in cells:
        http_case.validate(c)


# ── bytes expectations ───────────────────────────────────────────────────────


def test_bytes_expectation_needs_a_raw_body():
    assert (
        ex.check({"bytes": True, "len_eq": 3}, 200, {}, ex.MISSING, "", None)
        == "body bytes is absent"
    )
    assert (
        ex.check({"bytes": True, "len_eq": 3}, 200, {}, ex.MISSING, "", b"abc") is None
    )
    assert (
        ex.check({"bytes": True, "len_eq": 4}, 200, {}, ex.MISSING, "", b"abc")
        is not None
    )
    assert (
        ex.check({"bytes": True, "len_gt": 2}, 200, {}, ex.MISSING, "", b"abc") is None
    )
    assert (
        ex.check({"bytes": True, "starts_with": "RI"}, 200, {}, ex.MISSING, "", b"RIFF")
        is None
    )
    assert (
        ex.check({"bytes": True, "starts_with": "WA"}, 200, {}, ex.MISSING, "", b"RIFF")
        is not None
    )


def test_bytes_subject_validates_as_one_subject():
    ex.validate({"bytes": True, "len_gt": 1}, "t")
    with pytest.raises(ValueError):
        ex.validate({"bytes": True, "json": "x"}, "t")


# ── upload cells against a fake files route ──────────────────────────────────


class FakeFiles:
    """A files store that keeps the file part of a multipart upload byte for byte, with its type, and answers the content route."""

    def __init__(self, mangle=None):
        self.blobs: dict[str, tuple[bytes, str]] = {}
        self.mangle = mangle

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/files":
            body = request.read()
            fid = f"file-{len(self.blobs) + 1}"
            at = body.index(b'filename="')
            ctype = (
                body[body.index(b"Content-Type: ", at) + 14 :]
                .split(b"\r\n", 1)[0]
                .decode()
            )
            start = body.index(b"\r\n\r\n", at) + 4
            end = body.rindex(b"\r\n--")
            self.blobs[fid] = (body[start:end], ctype)
            return json_reply(200, {"id": fid, "object": "file"})
        if request.method == "GET" and path.endswith("/content"):
            fid = path.split("/")[3]
            if fid not in self.blobs:
                return json_reply(
                    404, {"error": {"message": "no file", "type": "not_found"}}
                )
            data, ctype = self.blobs[fid]
            if self.mangle:
                data = self.mangle(data)
            return httpx.Response(200, content=data, headers={"content-type": ctype})
        if request.method == "DELETE" and path.startswith("/v1/files/"):
            self.blobs.pop(path.split("/")[3], None)
            return json_reply(200, {"id": path.split("/")[3], "deleted": True})
        return json_reply(404, {"error": {"message": "nf", "type": "not_found"}})


def test_wav_roundtrip_passes_against_a_faithful_files_route():
    out = run_cell("upload_wav_files_roundtrip", fake(FakeFiles()))
    assert out.status == "PASS" and out.evidence["requests"][1][2] == 200


def test_wav_roundtrip_fails_when_the_route_truncates_the_bytes():
    store = FakeFiles(
        mangle=lambda d: d[: len(d) // 2]
    )  # a route that stores half the upload
    with pytest.raises(Fail, match="bytes"):
        run_cell("upload_wav_files_roundtrip", fake(store))


def test_png_and_arbitrary_bytes_roundtrip_passes_then_fails_on_a_changed_length():
    assert (
        run_cell("upload_png_and_arbitrary_bytes", fake(FakeFiles())).status == "PASS"
    )
    store = FakeFiles(mangle=lambda d: d + b"\x00")
    with pytest.raises(Fail):
        run_cell("upload_png_and_arbitrary_bytes", fake(store))


# ── transcription: a corrupt WAV must be refused ─────────────────────────────


def strict_asr(accept_corrupt: bool):
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        if accept_corrupt or wav_part_is_valid(body):
            return json_reply(200, {"text": ""})
        return json_reply(
            400,
            {
                "error": {
                    "message": "invalid WAV: RIFF size does not match",
                    "type": "invalid_request_error",
                }
            },
        )

    return handler


def test_corrupt_wav_is_refused_by_a_strict_route():
    assert (
        run_cell(
            "transcription_refuses_corrupt_wav", fake(strict_asr(accept_corrupt=False))
        )
        is not None
    )


def test_corrupt_wav_accepted_by_the_fake_is_a_fail():  # negative control
    with pytest.raises(Fail, match="status 200"):
        run_cell(
            "transcription_refuses_corrupt_wav", fake(strict_asr(accept_corrupt=True))
        )


def test_silent_wav_is_answered_not_refused():
    assert (
        run_cell(
            "transcription_answers_silent_wav", fake(strict_asr(accept_corrupt=False))
        )
        is not None
    )


# ── auth: a token-checking fake and a fake that forgets the token ────────────


def admin_fake(token: str | None, reply_without_token: int = 401):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models/load":
            if (
                token is not None
                and request.headers.get("authorization") != f"Bearer {token}"
            ):
                return json_reply(
                    reply_without_token,
                    {
                        "error": {
                            "message": "missing bearer token",
                            "type": "authentication_error",
                        }
                    },
                )
            return json_reply(
                400,
                {
                    "error": {
                        "message": "single engine: no model manager",
                        "type": "invalid_request_error",
                    }
                },
            )
        if request.url.path == "/v1/yunshu/models/fake-model/reload":
            return json_reply(
                401 if token is not None else 200,
                {"error": {"message": "no token", "type": "auth"}},
            )
        if request.url.path == "/v1/models":
            if (
                token is not None
                and request.headers.get("authorization") != f"Bearer {token}"
            ):
                return json_reply(
                    401,
                    {
                        "error": {
                            "message": "missing bearer token",
                            "type": "authentication_error",
                        }
                    },
                )
            return json_reply(200, {"object": "list", "data": [{"id": "fake-model"}]})
        return json_reply(404, {"error": {"message": "nf", "type": "not_found"}})

    return handler


def test_token_session_cells_pass_against_a_token_checking_app():
    assert (
        run_cell("models_load_admin_token", fake(admin_fake("verify-token-fixture")))
        is not None
    )
    assert (
        run_cell(
            "console_reload_refused_without_token",
            fake(admin_fake("verify-token-fixture")),
        )
        is not None
    )
    assert (
        run_cell(
            "token_session_gates_models_listing",
            fake(admin_fake("verify-token-fixture")),
        )
        is not None
    )


def test_missing_token_is_a_fail_when_the_app_answers_200():  # negative control: no auth enforced
    with pytest.raises(Fail, match="expected \\[401\\]"):
        run_cell("models_load_admin_token", fake(admin_fake(None)))
    with pytest.raises(Fail, match="expected \\[401\\]"):
        run_cell("console_reload_refused_without_token", fake(admin_fake(None)))
    with pytest.raises(Fail, match="expected \\[401\\]"):
        run_cell("token_session_gates_models_listing", fake(admin_fake(None)))


def test_auth_token_step_without_a_session_token_fails_loudly():
    cell = cell_of(
        "models_load_admin_token"
    )  # no auth_token in vars: a session without a token
    with pytest.raises(Fail, match="YUNSHU_AUTH_TOKEN"):
        http_case.run(
            cell,
            Ctx(
                client=fake(admin_fake("verify-token-fixture")),
                vars={"model": "fake-model"},
            ),
        )


def test_auth_token_step_sends_the_bearer_only_when_asked():
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return json_reply(401, {"error": {"message": "x", "type": "y"}})

    st = {
        "method": "GET",
        "path": "/v1/models",
        "auth": "token",
        "expect": [{"status": 401}],
    }
    cell = parse_cell(
        "t",
        {
            "covers": ["route:GET /v1/models"],
            "level": "L1",
            "kind": "http_case",
            "target": ["server"],
            "est_s": 1,
            "step": [st],
        },
        "t.toml",
    )
    http_case.run(cell, Ctx(client=fake(handler), vars={"auth_token": "tok"}))
    st_none = {**st, "auth": "none"}
    cell2 = parse_cell(
        "t2",
        {
            "covers": ["route:GET /v1/models"],
            "level": "L1",
            "kind": "http_case",
            "target": ["server"],
            "est_s": 1,
            "step": [st_none],
        },
        "t.toml",
    )
    http_case.run(cell2, Ctx(client=fake(handler), vars={"auth_token": "tok"}))
    assert seen == ["Bearer tok", None]


# ── the session: the token server, and its own readiness probe ───────────────


def test_token_env_overrides_the_session_auth_off_and_groups_apart():
    token_cell = cell_of("models_load_admin_token")
    plain = cell_of("load_refused_without_model_manager")
    assert dict(token_cell.env)["YUNSHU_AUTH_DISABLED"] == "0"
    merged = session.SESSION_ENV | dict(token_cell.env)
    assert (
        merged["YUNSHU_AUTH_DISABLED"] == "0"
        and merged["YUNSHU_AUTH_TOKEN"] == "verify-token-fixture"
    )
    assert session.SESSION_ENV["YUNSHU_AUTH_DISABLED"] == "1"
    groups = session.group_by_env(
        [token_cell, plain, cell_of("console_reload_refused_without_token")]
    )
    assert (
        len(groups) == 2
        and len(groups[tuple(sorted(dict(token_cell.env).items()))]) == 2
    )


class _Ready:
    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body


def _stub_server(env: dict) -> target.Server:
    srv = object.__new__(
        target.Server
    )  # no process: only the readiness probe is under test
    srv._env = env
    srv._argv = [
        "stand-in"
    ]  # a stand-in server has no /v1/yunshu/config: the effective-settings read is skipped
    srv.model_dir = Path("/nonexistent")
    srv.model_id = ""
    srv.url = "http://127.0.0.1:1"
    srv.log = Path("/dev/null")

    class Proc:
        def poll(self):
            return None

    srv.proc = Proc()
    srv._lost = set()
    srv._owns_port = lambda: (
        True
    )  # a fake process listens on no real port; these tests are about the probe headers
    return srv


def test_readiness_probe_sends_the_session_bearer(monkeypatch):
    seen: dict[str, dict] = {}

    def fake_get(url, **kw):
        seen[url] = kw.get("headers")
        if url.endswith("/health/ready"):
            return _Ready({"ready": True})
        return _Ready({"data": [{"id": "fake-model"}]})

    monkeypatch.setattr(target.httpx, "get", fake_get)
    srv = _stub_server(
        {"YUNSHU_AUTH_TOKEN": "verify-token-fixture", "YUNSHU_AUTH_DISABLED": "0"}
    )
    srv.wait_ready(timeout=5)
    assert srv.model_id == "fake-model"
    probe = {"X-Yunshu-Internal": "1"}  # stays out of the latency figures
    assert seen["http://127.0.0.1:1/v1/models"] == probe | {
        "Authorization": "Bearer verify-token-fixture"
    }
    # /health/ready is public: no credential
    assert seen["http://127.0.0.1:1/health/ready"] == probe


def test_readiness_probe_sends_no_credential_without_a_token(monkeypatch):
    seen = {}

    def fake_get(url, **kw):
        seen[url] = kw.get("headers")
        return _Ready(
            {"ready": True}
            if url.endswith("/health/ready")
            else {"data": [{"id": "m"}]}
        )

    monkeypatch.setattr(target.httpx, "get", fake_get)
    srv = _stub_server({})
    assert srv.token is None
    srv.wait_ready(timeout=5)
    assert all("Authorization" not in (h or {}) for h in seen.values())
