"""The declared family controls what the HTTP routes offer, forward and refuse."""

import base64

import pytest

from tests.unit.test_images_route_qwen21 import _client, _png
from yunshu_engine.arch.formats.picture_families import KLEIN, MING, QWEN_EDIT, SEEDVR2
from yunshu_engine.image_engine import ImageGenEngine
from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine


@pytest.fixture(autouse=True)
def auth(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")


def client_for(monkeypatch, family):
    cls = type("DeclaredPicture", (ImageGenEngine,), {})
    family.configure(cls)
    return _client(monkeypatch, cls)


@pytest.mark.parametrize("family", [KLEIN, MING])
def test_generation_uses_declared_defaults(monkeypatch, family):
    client, calls = client_for(monkeypatch, family)
    response = client.post(
        "/v1/images/generations",
        json={"model": "test", "prompt": "a fox", "size": "64x64"},
    )
    assert response.status_code == 200, response.text
    assert calls[0]["num_inference_steps"] == family.steps


@pytest.mark.parametrize("family", [SEEDVR2, QWEN_EDIT])
@pytest.mark.parametrize("multipart", [False, True])
def test_edit_and_prompt_free_upscale_are_reachable(monkeypatch, family, multipart):
    client, calls = client_for(monkeypatch, family)
    body = {"model": "test", "size": "64x64"}
    if family is QWEN_EDIT:
        body["prompt"] = "make it blue"
    else:
        body["softness"] = 0.4
    if multipart:
        response = client.post(
            "/v1/images/edits",
            data=body,
            files={"image": ("source.png", _png("red"), "image/png")},
        )
    else:
        response = client.post(
            "/v1/images/edits",
            json=body | {"image": base64.b64encode(_png("red")).decode()},
        )
    assert response.status_code == 200, response.text
    assert calls[0]["num_inference_steps"] == family.steps
    assert "denoise_strength" not in calls[0]
    if family is SEEDVR2:
        assert calls[0]["softness"] == 0.4
        assert calls[0]["prompt"] == ""


@pytest.mark.parametrize("route", ["generations", "edits"])
def test_prompt_enhancement_reaches_only_a_capable_model(monkeypatch, route):
    body = {"model": "test", "size": "64x64", "prompt": "fox", "enhance_prompt": True}
    if route == "edits":
        body["image"] = base64.b64encode(_png("red")).decode()
    client, calls = _client(monkeypatch, Qwen21ImageEngine)
    response = client.post(f"/v1/images/{route}", json=body)
    assert response.status_code == 200, response.text
    assert calls[0]["enhance_prompt"] is True
    client, calls = client_for(monkeypatch, KLEIN)
    response = client.post(f"/v1/images/{route}", json=body)
    assert response.status_code == 400 and "enhance_prompt" in response.text
    assert calls == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("negative_prompt", "bad"),
        ("enhance_prompt", True),
        ("partial_images", 1),
        ("background", "transparent"),
    ],
)
def test_klein_refuses_named_controls(monkeypatch, field, value):
    client, calls = client_for(monkeypatch, KLEIN)
    response = client.post(
        "/v1/images/generations",
        json={
            "model": "test",
            "prompt": "a fox",
            "size": "64x64",
            "stream": True,
            field: value,
        },
    )
    assert response.status_code == 400 and field in response.text
    assert calls == []


def test_ming_has_guidance_but_no_negative_prompt(monkeypatch):
    client, calls = client_for(monkeypatch, MING)
    response = client.post(
        "/v1/images/generations",
        json={"model": "test", "prompt": "a poster", "negative_prompt": "bad"},
    )
    assert response.status_code == 400 and "negative_prompt" in response.text
    assert calls == []


def test_softness_is_refused_by_name_for_other_edits(monkeypatch):
    client, calls = client_for(monkeypatch, QWEN_EDIT)
    response = client.post(
        "/v1/images/edits",
        json={
            "model": "test",
            "prompt": "edit",
            "softness": 0.3,
            "image": base64.b64encode(_png("red")).decode(),
        },
    )
    assert response.status_code == 400 and "softness" in response.text
    assert calls == []
