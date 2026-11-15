"""error_sweep: a refused request must be a 400/422 in the family's error shape; each seeded defect makes the cell fail."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors, runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402


def cell(**params):
    base = {"covers": ["route:x"], "level": "L0", "kind": "error_sweep", "family": "openai", "path": "/v1/x",
            "probe": [{"name": "bad", "body": {"n": 0}}, {"name": "null", "raw": "null"}]}  # fmt: skip
    return parse_cell("sweep", {**base, **params}, "t.toml")


def run(c, handler, model=None):
    client = httpx.Client(base_url="http://t", transport=httpx.MockTransport(handler))
    out, _ = runner.run_cell(c, Ctx(client=client, model=model))
    return out


OPENAI_ERR = {"error": {"message": "n must be >= 1", "type": "invalid_request_error"}}


def test_a_refusal_in_the_openai_shape_passes():
    assert run(cell(), lambda r: httpx.Response(400, json=OPENAI_ERR)).status == "PASS"


@pytest.mark.parametrize(
    ("resp", "needle"),
    [
        (httpx.Response(200, json={"ok": 1}), "status 200"),
        (httpx.Response(500, json=OPENAI_ERR), "status 500"),
        (
            httpx.Response(404, json=OPENAI_ERR),
            "status 404",
        ),  # an unknown model must not stand in for validation
        (httpx.Response(400, json={"error": "text"}), "not the OpenAI error shape"),
        (httpx.Response(400, text="not json"), "not JSON"),
    ],
)
def test_each_seeded_defect_fails(resp, needle):
    out = run(cell(), lambda r: resp)
    assert out.status == "FAIL" and needle in " ".join(out.reasons)


def test_family_shapes():
    anth = {"type": "error", "error": {"type": "invalid_request_error", "message": "m"}}
    assert (
        run(cell(family="anthropic"), lambda r: httpx.Response(400, json=anth)).status
        == "PASS"
    )
    assert (
        run(
            cell(family="anthropic"), lambda r: httpx.Response(400, json=OPENAI_ERR)
        ).status
        == "FAIL"
    )
    assert (
        run(
            cell(family="ollama"), lambda r: httpx.Response(400, json={"error": "bad"})
        ).status
        == "PASS"
    )


def test_a_served_probe_is_skipped_without_a_model_and_run_with_one():
    c = cell(probe=[{"name": "engine_only", "served": True, "body": {}}])
    assert run(c, lambda r: httpx.Response(503, json=OPENAI_ERR)).status == "PASS"
    assert (
        run(c, lambda r: httpx.Response(503, json=OPENAI_ERR), model={"id": "m"}).status
        == "FAIL"
    )


def test_every_path_of_a_list_is_probed():
    seen = []

    def h(r):
        seen.append(r.url.path)
        return httpx.Response(400, json=OPENAI_ERR)

    run(cell(path=["/a", "/b"]), h)
    assert sorted(set(seen)) == ["/a", "/b"]


def test_spec_lint():
    assert executors.lint(cell(probe=[])) != []
    assert executors.lint(cell(probe=[{"name": "x"}])) != []
    assert executors.lint(cell(probe=[{"name": "x", "body": {}, "raw": "1"}])) != []
    assert executors.lint(cell(family="grpc")) != []
