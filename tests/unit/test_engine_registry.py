"""EngineRegistry (python/yunshu_gateway/registry.py): the parity evidence for the deleted yunshu_gateway/engine module.

Single-engine mode, multi-model mode with a manager, the start lock, generation(), model discovery."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from yunshu_engine.model_manager import ModelManager
from yunshu_gateway.registry import EngineRegistry

GATEWAY = Path(__file__).resolve().parents[2] / "python" / "yunshu_gateway"


class FakeEngine:
    def __init__(self, model_name="m", ids=(), running=True):
        self.model_name = model_name
        self._running = running
        self._ids = set(ids) or {model_name}
        self.starts = 0

    @property
    def is_running(self):
        return self._running

    def resolve_model_id(self, model_id):
        return model_id if model_id in self._ids else None

    async def start(self):
        self.starts += 1
        await asyncio.sleep(0.01)
        self._running = True


class FakeManager:
    """The slice of ModelManager the registry uses: get_entry, list_entries, async get_engine."""

    def __init__(self, engines):
        self.entries = {
            mid: SimpleNamespace(
                model_id=mid,
                model_path=f"/m/{mid}",
                engine=e,
                load_time=1.0,
                is_loaded=True,  # an entry that holds an engine
            )
            for mid, e in engines.items()
        }

    def get_entry(self, model_id):
        return self.entries.get(model_id)

    def list_entries(self):
        return list(self.entries.values())

    async def get_engine(self, model_id):
        return self.entries[model_id].engine

    _replacement = ModelManager._replacement

    def resolve_model_id(self, model_id):
        # the real rule (exact, case, provider prefix, aliases) over these entries
        self._entries = self.entries
        return ModelManager.resolve_model_id(self, model_id)

    _resolve_alias = ModelManager._resolve_alias


def test_single_engine_mode_and_display_id():
    reg = EngineRegistry()
    assert reg.get_engine() is None
    engine = FakeEngine("Qwen")
    reg.set_engine(engine, "shown")
    assert reg.get_engine() is engine
    assert reg.engine is engine and reg.display_model_id == "shown"
    reg.set_engine(engine)
    assert reg.display_model_id is None
    reg.set_engine(None)
    assert reg.get_engine() is None


@pytest.mark.asyncio
async def test_single_engine_resolves_by_engine_and_starts_it():
    reg = EngineRegistry()
    engine = FakeEngine("Qwen", running=False)
    reg.set_engine(engine)
    assert await reg.get_engine_for_model("Qwen") is engine
    assert engine.starts == 1 and engine.is_running
    with pytest.raises(KeyError, match="not loaded"):
        await reg.get_engine_for_model("other")
    empty = EngineRegistry()
    with pytest.raises(KeyError, match="not loaded"):
        await empty.get_engine_for_model("Qwen")


@pytest.mark.asyncio
async def test_multi_model_resolution_exact_case_and_provider_prefix():
    a, b = FakeEngine("a"), FakeEngine("b")
    reg = EngineRegistry()
    reg.model_manager = FakeManager({"Qwen3-8B": a, "other": b})
    assert await reg.get_engine_for_model("Qwen3-8B") is a
    assert await reg.get_engine_for_model("qwen3-8b") is a
    assert await reg.get_engine_for_model("mlx-community/Qwen3-8B") is a
    assert await reg.get_engine_for_model("org/sub/OTHER") is b
    with pytest.raises(KeyError, match="Model 'nope' not found in model manager"):
        await reg.get_engine_for_model("nope")


@pytest.mark.asyncio
async def test_start_lock_starts_one_unloaded_engine_once():
    engine = FakeEngine("m", running=False)
    reg = EngineRegistry()
    reg.model_manager = FakeManager({"m": engine})
    got = await asyncio.gather(*(reg.get_engine_for_model("m") for _ in range(8)))
    assert all(g is engine for g in got)
    assert engine.starts == 1


def test_generation_changes_with_engine_and_manager_entries():
    reg = EngineRegistry()
    g0 = reg.generation()
    reg.set_engine(FakeEngine("x"))
    g1 = reg.generation()
    assert g1 != g0 and reg.generation() == g1
    mgr = FakeManager({"m": FakeEngine("m")})
    reg.model_manager = mgr
    g2 = reg.generation()
    assert g2 != g1
    mgr.entries["m"].engine = FakeEngine("m2")
    g3 = reg.generation()
    assert g3 != g2
    mgr.entries["m"].load_time = 2.0
    assert reg.generation() != g3


def test_init_model_manager_registers_discovered_models(tmp_path):
    for name in ("alpha", "beta"):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (d / "model.safetensors").write_bytes(b"\0" * 1024)
    (tmp_path / "not-a-model").mkdir()
    reg = EngineRegistry()
    manager = reg.init_model_manager(max_memory_bytes=None, models_dir=str(tmp_path))
    assert reg.model_manager is manager
    ids = {e.model_id for e in manager.list_entries()}
    assert {"alpha", "beta"} <= ids and "not-a-model" not in ids
    assert reg.init_model_manager().list_entries() == []


def test_no_gateway_engine_module_and_no_module_level_engine_global():
    assert not (GATEWAY / "engine").exists()
    assert not (GATEWAY / "engine.py").exists()
    offenders = []
    for path in GATEWAY.rglob("*.py"):
        for line in path.read_text().splitlines():
            if line.startswith(("_engine", "_model_manager", "_display_model_id")):
                offenders.append(f"{path.relative_to(GATEWAY)}: {line}")
    assert offenders == []


def test_no_route_takes_the_registry_as_a_request_parameter():
    """A handler parameter typed EngineRegistry is read as a query / body field by FastAPI (omni_speech_stream did):
    routes reach the registry through request.app.state.registry."""
    from yunshu_gateway.main import create_app

    app = create_app()
    assert app.state.registry is not None
    offenders = []
    for route in app.routes:
        dependant = getattr(route, "dependant", None)
        if dependant is None:
            continue
        params = [
            p.name
            for p in (
                *dependant.query_params,
                *dependant.path_params,
                *dependant.header_params,
                *dependant.cookie_params,
                *dependant.body_params,
            )
        ]
        if "registry" in params:
            offenders.append(route.path)
    assert offenders == []
    assert app.openapi()["paths"]
