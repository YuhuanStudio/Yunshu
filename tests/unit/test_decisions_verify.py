"""The real-model verifier's check logic, driven structurally against a fake engine."""

from __future__ import annotations

import httpx
import pytest

from tests.support.harness_path import use_harness

use_harness()
import decisions_verify as dv  # noqa: E402

from yunshu_engine.decision_engine import DecisionEngine, DecisionResult  # noqa: E402


class IdWeightedEngine(DecisionEngine):
    """Probabilities depend only on the option ids, like the real head (order invariant)."""

    def __init__(self):
        super().__init__("/nonexistent/fake")
        self._model = object()
        self.supports_multimodal = True

    async def decide(self, req):
        out = []
        for q in req.questions:
            if q.kind == "predicate":
                out.append([0.7, 0.3])
                continue
            if q.kind == "score":
                w = [i + 1.0 for i in range(len(q.options))]
            else:
                w = [float(sum(map(ord, o.id)) % 7 + 1) for o in q.options]
            out.append([x / sum(w) for x in w])
        return DecisionResult(out, 100)


def test_structural_checks_pass_against_a_fake_engine(monkeypatch):
    import openai

    from yunshu_gateway.main import create_app
    from yunshu_gateway.routers import decisions

    engine = IdWeightedEngine()

    async def resolve(_r, _):
        return engine

    monkeypatch.setattr(decisions, "_resolve_decision_engine", resolve)
    app = create_app()
    # sync clients over an ASGI app: run the app through httpx's async transport in a thread
    with anyio_portal() as portal:
        http = SyncASGI(app, portal)
        oa = openai.OpenAI(api_key="k", base_url="http://t/v1", http_client=http)
        out = dv.run_checks(oa, http, "fake", semantic=False)
    assert (
        out["order_invariance_max_prob_delta"] == 0
        and out["repeat_max_prob_delta"] == 0
    )
    assert out["bool_choice"]["choice"] in (True, False)


def test_expect_fails_closed():
    with pytest.raises(dv.CheckError):
        dv.expect(False, "x")


# a minimal sync httpx client over an ASGI app (httpx has no sync ASGI transport)
class anyio_portal:  # noqa: N801
    def __enter__(self):
        import anyio.from_thread

        self._cm = anyio.from_thread.start_blocking_portal()
        return self._cm.__enter__()

    def __exit__(self, *a):
        return self._cm.__exit__(*a)


class _Transport(httpx.BaseTransport):
    def __init__(self, app, portal):
        self.t = httpx.ASGITransport(app=app)
        self.portal = portal

    def handle_request(self, request):
        async def go():
            req = httpx.Request(
                request.method,
                request.url,
                headers=request.headers,
                content=request.read(),
            )
            resp = await self.t.handle_async_request(req)
            body = b"".join([c async for c in resp.stream])
            return httpx.Response(
                resp.status_code, headers=resp.headers, content=body, request=request
            )

        return self.portal.call(go)


class SyncASGI(httpx.Client):
    def __init__(self, app, portal):
        super().__init__(transport=_Transport(app, portal), base_url="http://t")


def test_a_parent_folder_of_checkpoints_fails_before_any_server_starts(tmp_path):
    (tmp_path / "Clef-MLX-4bit").mkdir()
    with pytest.raises(SystemExit) as exc:
        dv.require_checkpoint(str(tmp_path))
    assert "config.json" in str(exc.value)
    (tmp_path / "config.json").write_text("{}")
    dv.require_checkpoint(str(tmp_path))


def test_every_check_announces_itself(capsys):
    dv.progress("check 1: x")
    assert "check 1: x" in capsys.readouterr().out


def test_tiny_clef_head_matches_the_real_file_schema():
    import os
    from pathlib import Path

    from yunshu_engine.decision_engine import expected_head_shapes, read_head_config
    from yunshu_verify import paths
    from yunshu_verify.tinyckpt import read_header

    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / "clef"
    if not (model / "joint_head.safetensors").is_file():
        pytest.skip("tiny/clef is not installed")
    expected = expected_head_shapes(read_head_config(model))
    actual = read_header(model / "joint_head.safetensors")
    assert {key: tuple(shape) for key, (_, shape) in actual.items()} == expected
