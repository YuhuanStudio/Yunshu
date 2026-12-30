"""Native image work always owns a measured workspace lease, or is refused."""

from dataclasses import replace
from pathlib import Path

import pytest

from yunshu_engine.arch.formats.picture_families import (
    KLEIN,
    MING,
    QWEN_EDIT,
    SEEDVR2,
    PictureWorkspace,
)
from yunshu_engine.memory_admission import GIB, HostMemory, MemoryAdmissionError
from yunshu_engine.memory_ledger import Kind, MemoryLedger
from yunshu_engine.mflux_image_engine import MfluxImageEngine


def measured_engine():
    engine = MfluxImageEngine(KLEIN.key)
    engine._family = replace(
        KLEIN,
        max_side=2048,
        workspace=(
            PictureWorkspace(512, 0, GIB, "synthetic unit fixture"),
            PictureWorkspace(512, 4, 3 * GIB, "synthetic unit fixture"),
            PictureWorkspace(1024, 0, 5 * GIB, "synthetic unit fixture"),
            PictureWorkspace(1024, 4, 8 * GIB, "synthetic unit fixture"),
        ),
    )
    return engine


def test_estimate_uses_next_measured_square_and_all_references():
    engine = measured_engine()
    estimate = engine.workspace_bytes
    assert (
        estimate("generate_image", {"width": 256, "height": 512})
        == engine._family.workspace[0].reservation
    )
    assert (
        estimate("generate_image", {"width": 512, "height": 528})
        == engine._family.workspace[2].reservation
    )
    assert estimate("generate_image", {}) == engine._family.workspace[2].reservation
    for count in (1, 4):
        refs = [b"uploaded"] * count
        flat = {"width": 512, "height": 512, "images": refs}
        bound = {"width": 512, "height": 512, "kwargs": {"images": refs}}
        assert (
            estimate("generate_image", flat)
            == estimate("generate_image", bound)
            == engine._family.workspace[1].reservation
        )
    assert (
        estimate("generate", {"width": 512, "height": 512, "image": b"upload"})
        == engine._family.workspace[1].reservation
    )
    with pytest.raises(ValueError, match="images:"):
        estimate("generate_image", {"images": [b"x"] * 5})


def test_beyond_a_measured_side_is_refused_even_when_area_is_smaller():
    engine = measured_engine()
    with pytest.raises(ValueError, match="size:.*1024x1024"):
        engine.workspace_bytes("generate_image", {"width": 2048, "height": 64})


@pytest.mark.parametrize("family", [QWEN_EDIT, MING])
def test_unmeasured_families_never_admit_with_zero(family):
    engine = MfluxImageEngine(family.key)
    with pytest.raises(ValueError, match="size:.*no measured workspace"):
        engine.workspace_bytes(
            "generate_image",
            {
                "width": 64,
                "height": 64,
                "images": [b"x"] if family.minimum_references else [],
            },
        )


def test_workspace_margin_rounds_up():
    point = PictureWorkspace(512, 4, GIB + 1, "unit fixture")
    assert point.reservation >= point.nbytes * 1.1
    assert point.reservation % (1 << 20) == 0


@pytest.mark.parametrize(
    "side,references,nbytes,source",
    [
        (512, 0, 0, "zero is not a measurement"),
        (512, 0, -1, "invalid"),
        (512, -1, GIB, "invalid"),
        (0, 0, GIB, "invalid"),
        (512, 0, GIB, ""),
    ],
)
def test_invalid_measurements_cannot_silently_restore_zero_admission(
    side, references, nbytes, source
):
    with pytest.raises(ValueError, match="workspace:"):
        PictureWorkspace(side, references, nbytes, source)


@pytest.mark.parametrize("references", [0, 4])
async def test_decorated_entry_acquires_real_ledger_lease_before_native_work(
    monkeypatch, references
):
    from yunshu_engine import memory_ledger

    engine = measured_engine()
    amount = engine.workspace_bytes(
        "generate_image", {"width": 512, "height": 512, "images": [b"x"] * references}
    )
    ledger = MemoryLedger(
        read=lambda: HostMemory(
            total=64 * GIB, available=40 * GIB, swap_used=0, level=1
        ),
        active_bytes=lambda: 12 * GIB,
        working_set=lambda: 48 * GIB,
        submit=lambda fn: None,
    )
    monkeypatch.setattr(memory_ledger, "get_ledger", lambda: ledger)
    monkeypatch.setattr(engine, "_arguments", lambda *a: ({"seed": 7}, []))

    async def run(_parts, _cancel):
        assert ledger.total(Kind.WORKSPACE) == amount
        assert ledger.busy() and engine.has_active_requests()
        return b"png"

    monkeypatch.setattr(engine, "_run", run)
    assert (
        await engine.generate_image(
            "fox",
            width=512,
            height=512,
            images=[b"x"] * references,
            embed_metadata=False,
        )
        == b"png"
    )
    assert ledger.total(Kind.WORKSPACE) == 0 and not engine.has_active_requests()


async def test_chat_cache_pressure_refuses_image_before_it_runs(monkeypatch):
    from yunshu_engine import memory_ledger

    engine = measured_engine()
    ledger = MemoryLedger(
        read=lambda: HostMemory(
            total=64 * GIB, available=2 * GIB, swap_used=0, level=1
        ),
        active_bytes=lambda: 46 * GIB,
        working_set=lambda: 48 * GIB,
        submit=lambda fn: None,
    )
    monkeypatch.setattr(memory_ledger, "get_ledger", lambda: ledger)
    ran = []

    async def run(*a):
        ran.append(True)

    monkeypatch.setattr(engine, "_run", run)
    with pytest.raises(MemoryAdmissionError):
        await engine.generate_image("fox", images=[b"x"] * 4)
    assert ran == [] and ledger.refusals == 1
    assert ledger.total(Kind.WORKSPACE) == 0 and not engine.has_active_requests()


def test_upscaler_requires_its_source_before_admission():
    engine = MfluxImageEngine(SEEDVR2.key)
    with pytest.raises(ValueError, match="images:"):
        engine.workspace_bytes("generate_image", {})


@pytest.mark.parametrize("family,references", [(KLEIN, 0), (KLEIN, 4), (SEEDVR2, 1)])
def test_real_checkpoint_limits_admit_only_measured_envelopes(family, references):
    from yunshu_engine.media_facts import request_parameters

    engine = MfluxImageEngine(family.key)
    params = {"images": [b"uploaded"] * references}
    for side in (64, 512, 1024, family.max_side):
        estimate = engine.workspace_bytes(
            "generate_image", params | {"width": side, "height": side}
        )
        applicable = [
            p for p in family.workspace if p.side >= side and p.references >= references
        ]
        assert estimate > 0
        assert estimate >= applicable[0].nbytes * 1.1
    with pytest.raises(ValueError, match="size:"):
        engine.workspace_bytes(
            "generate_image", params | {"width": family.max_side + 64, "height": 64}
        )
    descriptor = request_parameters("image", Path(family.key), {})
    assert descriptor["size"]["max"] == family.max_side


def test_real_seed_measurements_bound_a_rectangle_and_default_size():
    engine = MfluxImageEngine(SEEDVR2.key)
    params = {"kwargs": {"images": [b"source"]}}
    assert (
        engine.workspace_bytes("generate_image", params)
        == SEEDVR2.workspace[0].reservation
    )
    assert (
        engine.workspace_bytes(
            "generate_image", params | {"width": 512, "height": 2048}
        )
        == SEEDVR2.workspace[1].reservation
    )


@pytest.mark.parametrize("references", [0, 1, 2, 3, 4])
def test_klein_large_rectangle_reserves_measured_2048_envelope(references):
    engine = MfluxImageEngine(KLEIN.key)
    assert KLEIN.max_side == 2048
    point = KLEIN.workspace[-1 if references else -2]
    assert point.side == 2048
    assert (
        engine.workspace_bytes(
            "generate_image",
            {"width": 2048, "height": 512, "images": [b"upload"] * references},
        )
        == point.reservation
    )


@pytest.mark.parametrize("unmeasured", [False, True])
def test_http_size_refusal_names_the_limit_before_the_native_call(
    monkeypatch, unmeasured
):
    from types import MethodType

    from tests.support.gateway_registry import registry
    from tests.unit.test_images_route_qwen21 import _client

    client, calls = _client(monkeypatch, MfluxImageEngine)
    engine = registry().model_manager._e
    engine._family = MING if unmeasured else measured_engine()._family
    engine._family.configure(engine)
    engine._model_path = engine._family.key
    engine._model = object()
    engine.generate_image = MethodType(MfluxImageEngine.generate_image, engine)
    response = client.post(
        "/v1/images/generations",
        json={
            "model": "test",
            "prompt": "a fox",
            "size": "2048x2048" if not unmeasured else "64x64",
        },
    )
    assert response.status_code == 400, response.text
    assert "size:" in response.text
    assert ("no measured workspace" if unmeasured else "1024x1024") in response.text
    assert calls == [] and not engine.has_active_requests()
