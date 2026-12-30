"""Shared fixtures for unit tests."""

import os as _os
import sys as _sys
import tempfile as _tempfile

# The dev tools (yunshu-verify, agentbench, the agentic runner) default to this machine's build volume and main
# checkout venv. Unit tests must never write there, and CI has neither: point them at a throwaway root
# and the running interpreter before any test module imports them.
_DEV_ROOT = _tempfile.mkdtemp(prefix="yunshu-unit-devroot-")
_os.environ["YV_ROOT"] = _os.path.join(_DEV_ROOT, "verify")
_os.environ["AGENTIC_BUILD"] = _os.path.join(_DEV_ROOT, "agentic")
_os.environ["AGENTBENCH_ROOT"] = _os.path.join(_DEV_ROOT, "agentbench")
# Stores, keys, caches and config default to ~/.yunshu (Path.home()). A unit test must never write
# into the developer's real home (scripted chat completions piled up in ~/.yunshu/chat_completions),
# so every test runs with HOME pointed at the throwaway root, removed when the session ends.
_os.makedirs(_os.path.join(_DEV_ROOT, "home"), exist_ok=True)
_os.environ["HOME"] = _os.path.join(_DEV_ROOT, "home")
import atexit as _atexit
import shutil as _shutil

_atexit.register(_shutil.rmtree, _DEV_ROOT, True)

import os
from unittest.mock import MagicMock

import pytest

# before anything that builds a stream or asks for Metal: a CPU-only run (scripts/dev/cputest) puts MLX on the CPU here
from tests.support import cpu_only  # noqa: E402

cpu_only.activate()

# the suite measures the kernels that are served: MLX reads these once, before its first GPU op
from yunshu_engine.mlx_env import serving_env  # noqa: E402

_os.environ.update(serving_env())

# helper modules (tests/support: fullcmp stubs, bench_guard, m5_gpu_gate ...) import by bare name, whichever file runs first
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(
    0,
    _os.path.join(
        _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "support"
    ),
)
from bench_guard import CENSUS, bench_missing  # noqa: E402
from m5_gpu_gate import inside_gpuq, m5_gpu_run_here  # noqa: E402

from tests.support import slow_dump  # noqa: E402
from tests.support.gateway_registry import gateway_registry  # noqa: E402,F401
from tests.support.leftovers import PRODUCT, Watch, is_fake_or_hook  # noqa: E402

_UPSTREAM_WATCH = Watch()
_PRODUCT_WATCH = Watch(names=PRODUCT.__contains__, fake=is_fake_or_hook)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    """Baseline before the test's first fixture (modules imported since the last test are added, unjudged)."""
    _UPSTREAM_WATCH.check(None)
    _PRODUCT_WATCH.check(None)
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """A test past 45 s writes where it waits (before the 60 s faulthandler of the long runs, which cuts the main thread)."""
    timer = slow_dump.arm(item.nodeid, 45)
    try:
        return (yield)
    finally:
        timer.cancel()


def pytest_terminal_summary(terminalreporter):
    """With failures, say which tests left upstream classes patched: an order-dependent failure starts there."""
    left = _UPSTREAM_WATCH.installs()
    if left and terminalreporter.stats.get("failed"):
        terminalreporter.section("upstream patches left by earlier tests")
        for line in left[:60]:
            terminalreporter.write_line(line)
        if len(left) > 60:
            terminalreporter.write_line(f"... and {len(left) - 60} more")


@pytest.fixture(autouse=True, scope="module")
def _no_dflash_context_leak_across_modules():
    """Preparing a DFlash drafter installs the drafter-context patches (``arch.qwen35.dflash_context``: the greedy verify hook on the
    target's LanguageModel class, the drafter's windowed attention). A module that did so leaves them on the real classes for every
    later module (the install-registry / omlx teardown ``delattr`` failures): undo them when the module ends."""
    yield
    import sys

    mod = sys.modules.get("yunshu_engine.arch.qwen35.dflash_context")
    if mod is not None and (mod._STATE["installed"] or len(mod._PATCHES)):
        mod.uninstall()


@pytest.fixture(autouse=True)
def _tiny_fixture_models_are_silu(request, monkeypatch):
    """The MLP probe never defaults the gate activation (a config that names none is 'other'); the tiny test models are built
    from mlx-lm args classes with no config.json behind them and are SiLU, so the probe reads SiLU for them. A test that checks
    the fail-closed rule asks for ``real_activation_probe``."""
    if "real_activation_probe" in request.fixturenames:
        return
    from yunshu_engine.arch.plan_probes import mlp as probe

    real = probe._gate_activation
    monkeypatch.setattr(probe, "_gate_activation", lambda cfg: real(cfg) or "silu")


@pytest.fixture(autouse=True)
def _flashnext_kernels_stay_with_their_test():
    """A Flash-Next load installs its kernels process-wide. Two of them change what a later test of the worker
    computes on upstream or stand-in classes, so a test that installed one puts it back: the fused
    hyper-connection loop (stand-in models then take the kernel path) and the fused RMS norm (the upstream side
    of the attention prologue comparison rounds differently, B-524). One installed by a wider-scoped fixture is
    already on before this runs and stays."""
    import sys

    prefix = "yunshu_engine.arch.qwen4.kernels."

    def installed(module) -> bool:
        if module is None:
            return False
        if hasattr(module, "_STATE"):
            return bool(module._STATE["installed"])
        return bool(module._PATCHES._saved)

    names = [prefix + "tf_hc_forward", prefix + "fused_rms_norm"]
    was = {name: installed(sys.modules.get(name)) for name in names}
    yield
    for name in names:
        module = sys.modules.get(name)
        if installed(module) and not was[name]:
            module.uninstall()


@pytest.fixture(autouse=True)
def _runners_are_forgotten_with_their_test():
    """Every ``BatchRunner`` of the process is asked whether a request of its waits for memory. One a test left behind with stand-in
    jobs in its queue (a cycle keeps it alive until the next collection) would answer in a later test's step."""
    import sys

    module = sys.modules.get("yunshu_engine.serving.work_scheduler")
    was = set(module.PRESENCE._runners) if module else set()
    if module is not None:
        # nobody of an earlier test still keeps a new background turn waiting
        module.PRESENCE._served.zero_at = float("-inf")
    yield
    module = sys.modules.get("yunshu_engine.serving.work_scheduler")
    if module is not None:
        for runner in set(module.PRESENCE._runners) - was:
            module.PRESENCE._runners.discard(runner)


def _fake_originals() -> dict[str, list[str]]:
    """Registered PatchSets that still hold, as "the value to restore", a callable defined outside mlx / yunshu_engine (a test's fake
    that was monkeypatched onto the class the kernel then patched over): module name -> ["Class.attr (fake from tests.x)", ...]."""
    import sys

    registry = sys.modules.get("yunshu_engine.kernels.install_registry")
    out: dict[str, list[str]] = {}
    if registry is None:
        return out
    for name, entry in registry._ENTRIES.items():
        patches = entry.patches
        for target, attr, old in list(getattr(patches, "_saved", ())):
            try:
                owner = getattr(old, "__module__", None)
            # an object with a raising __getattr__ (torch.classes) is not a test's fake
            except Exception:
                continue
            if (
                callable(old)
                and isinstance(owner, str)
                and not owner.startswith(
                    ("mlx", "yunshu_engine", "builtins", "transformers")
                )
            ):
                out.setdefault(name, []).append(
                    f"{getattr(target, '__name__', target)}.{attr} (from {owner})"
                )
    return out


@pytest.fixture(autouse=True)
def _kernel_patchsets_restore_before_monkeypatch_undo(monkeypatch):
    """Depends on ``monkeypatch`` so it is torn down FIRST: a kernel PatchSet that saved a monkeypatched fake as "the value to restore" is
    uninstalled while the fake is still the class value (so the fake goes back), and monkeypatch then puts the real one back. The other order
    leaves the fake on the real upstream class after the next uninstall / restore_all in the worker."""
    yield
    import sys

    registry = sys.modules.get("yunshu_engine.kernels.install_registry")
    if registry is None:
        return
    for name in list(_fake_originals()):
        registry._ENTRIES[name].uninstall()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """After every fixture of a test is torn down, no kernel PatchSet may hold a TEST's fake as "the value to restore" (a test that monkeypatches
    an upstream method with a fake and then installs a kernel over it, and ends without uninstalling, leaves the fake in the PatchSet: the
    next uninstall / restore_all in the worker puts it back on the real upstream class: the dflash / qsa 'Invalid type str received in array
    initialization' failures, and the attn_prefill sdpa leak before it). The leaking test fails by name and the PatchSet is restored so the next
    test starts clean. Also: no fake ``_causal_conv1d_decode`` may stay on the real Qwen3.5 GatedDeltaNet class."""
    import sys

    result = yield
    problems = []
    fakes = _fake_originals()
    if fakes:
        registry = sys.modules["yunshu_engine.kernels.install_registry"]
        for name in fakes:
            try:
                registry._ENTRIES[
                    name
                    # the saved originals are fakes: dropping them is the only clean undo
                ].patches._saved.clear()
            except Exception as exc:
                problems.append(f"{name}: could not drop leaked records: {exc}")
        problems.append(
            f"{item.nodeid} left a kernel PatchSet holding a test fake as the value to restore: {fakes}"
        )
    mod = sys.modules.get("mlx_vlm.models.qwen3_5.language")
    fn = getattr(
        getattr(mod, "Qwen3_5GatedDeltaNet", None), "_causal_conv1d_decode", None
    )
    if fn is not None:
        name = getattr(fn, "__module__", "") or ""
        if not name.startswith(("mlx_vlm", "yunshu_engine")):
            problems.append(
                f"{item.nodeid} left a fake _causal_conv1d_decode on Qwen3_5GatedDeltaNet ({name!r})"
            )
    leaked = _gateway_leaks(item)
    if leaked:
        problems.append(
            f"{item.nodeid} left gateway module attributes replaced (use monkeypatch): {', '.join(leaked)}"
        )
    _UPSTREAM_WATCH.check(item.nodeid)
    _PRODUCT_WATCH.check(item.nodeid)
    # judged at the end of a file: a module fixture may hold a stand-in for its whole module
    if nextitem is None or nextitem.path != item.path:
        problems += _UPSTREAM_WATCH.take_fakes() + _PRODUCT_WATCH.take_fakes()
    assert not problems, "; ".join(problems)
    return result


_MODULE_CACHES = (
    ("yunshu_gateway.server_tools.search", "_search_cache"),
    ("yunshu_gateway.stored_responses", "_response_store"),
    ("yunshu_gateway.memory_ledger", "_weight_cache"),
)


@pytest.fixture(autouse=True)
def _quiet_host_memory(request, monkeypatch):
    """The verify runner samples the host's swap before every cell and stops the session as INFRA on a swapping host. A unit test that runs a
    session through a fake server must not depend on the machine's memory state (a shared M3 swapping 9 GB turned 14 spec-stage tests and a
    session test INFRA in full runs while they passed alone). ``sample()`` answers a quiet host unless a test passes its own ``run`` or is
    marked ``real_hostmem`` (the two tests that read the real sysctl / vm_stat)."""
    if request.node.get_closest_marker("real_hostmem"):
        return
    from yunshu_verify import hostmem

    real = hostmem.sample

    def quiet(run=None):
        if run is not None:
            return real(run)
        return {"t": 0.0, "swap_gb": 0.0, "avail_gb": 64.0, "swapouts": 0}

    monkeypatch.setattr(hostmem, "sample", quiet)


@pytest.fixture(autouse=True)
def _clear_module_caches():
    """Process-global caches start and end every test empty: a test that fills one (and clears it only at its own start,
    or not on failure) must not change what the next test in the worker sees."""
    import sys

    def clear():
        for mod, name in _MODULE_CACHES:
            cache = getattr(sys.modules.get(mod), name, None)
            if cache is not None:
                cache.clear()

    clear()
    yield
    clear()


@pytest.fixture
def without_memory_admission(monkeypatch):
    """For tests whose engine runs a stub pipeline: the ledger's estimate for a real image pipeline (5 to 15 GiB) is not what they
    test, and a small host (the hosted runner's ~3.7 GiB working set) would refuse it before the stub ran."""
    monkeypatch.setenv("YUNSHU_MEMORY_ADMISSION", "0")


@pytest.fixture(autouse=True)
def _fresh_memory_ledger():
    """The memory ledger is process-wide state (leases, the residency budget, busy sources, the idle timer): every test
    starts and ends with a new one, so a lease or a budget a test leaves behind cannot change the next test's admission."""
    from yunshu_engine.memory_ledger import get_ledger, reset_ledger

    reset_ledger()
    # a request that ends arms the idle schedule; its collect / trim / wired-limit beat must not run MLX work or
    # leave the process-wide wired-limit state behind in a unit test
    get_ledger()._submit = lambda fn: None
    yield
    reset_ledger()


@pytest.fixture(autouse=True)
def _fresh_buffer_cache():
    """The restore pool, its idle counters and the standing-slot holders are process-wide (kernels/buffer_cache): a test that
    leaves a pooled set, an idle count or a holder behind changes what the next test's follow-up resumes from (a standing
    reply cache dropped by another test's pool aging made test_round_driver_followup_retry resume from the grid checkpoint)."""
    import sys

    def reset():
        bc = sys.modules.get("yunshu_engine.kernels.buffer_cache")
        # a test may stub the module
        if bc is not None and hasattr(bc, "_RESTORE_BUFFERS"):
            bc._RESTORE_BUFFERS.clear()
            bc._STANDING_HOLDERS.clear()
            for k in ("idle_offers", "pool_used"):
                bc._STATE.pop(k, None)

    reset()
    yield
    reset()


@pytest.fixture
def real_activation_probe():
    """Marker fixture: run with the probe as shipped (no SiLU default for fixtures)."""


@pytest.fixture(autouse=True)
def _disable_auth(request):
    """Disable auth for all unit tests by default.

    Auth-related tests (auth, rbac, middleware) manage their own auth env
    and are exempted from the global disable.
    """
    modname = request.module.__name__ if request.module else ""

    is_auth_test = any(kw in modname.lower() for kw in ("auth", "rbac", "middleware"))
    if is_auth_test:
        yield
        return

    old = os.environ.get("YUNSHU_AUTH_DISABLED")
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    yield
    if old is None:
        os.environ.pop("YUNSHU_AUTH_DISABLED", None)
    else:
        os.environ["YUNSHU_AUTH_DISABLED"] = old


@pytest.fixture(autouse=True)
def _no_user_config(tmp_path, monkeypatch):
    """Tests never read the developer's ~/.yunshu/config.toml."""
    from yunshu_engine import settings

    monkeypatch.setattr(
        settings, "user_config_path", lambda: tmp_path / "user-config.toml"
    )
    # and never the values an earlier test's file left in the cache
    for name in ("_file_values", "_file_path_loaded", "_file_checked"):
        monkeypatch.setattr(settings, name, None)


@pytest.fixture(autouse=True)
def _no_m3_idle_probe(monkeypatch):
    """gpuq daemon-loop tests never ssh to the laptop for its idle time."""
    monkeypatch.setenv("GPUQ_M3_IDLE_S", "0")


@pytest.fixture(autouse=True)
def _no_mlx_pin_check(request, monkeypatch):
    """A/B and refequiv tests name historical commits that predate the MLX main pin; the pin check has its own tests."""
    if request.module.__name__.endswith("test_verify_mlxpin"):
        return
    from yunshu_verify import abrun

    monkeypatch.setattr(abrun, "check_mlx_pins", lambda *arms: None)


@pytest.fixture(autouse=True)
def _mcp_connector_loopback(monkeypatch):
    """The fake MCP servers in the tests listen on 127.0.0.1; the product default blocks that."""
    monkeypatch.setenv("YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE", "1")


@pytest.fixture(autouse=True, scope="session")
def _fast_drain():
    """Zero drain timeout for all tests — avoids 30s wait on app teardown."""
    os.environ["YUNSHU_DRAIN_TIMEOUT"] = "0"
    yield
    os.environ.pop("YUNSHU_DRAIN_TIMEOUT", None)


@pytest.fixture
def mock_engine():
    """A minimal mock Engine that simulates a loaded+running state."""
    from yunshu_engine.types import EngineConfig

    engine = MagicMock()
    engine._model_name = "test-model"
    engine._model = MagicMock()
    engine._running = True
    engine._loaded = True
    engine._model_path = "/models/test-model"
    engine.config = EngineConfig()
    yield engine


@pytest.fixture
def set_engine(mock_engine):
    """Serve a mock engine from the test's registry, yield it, then clear."""
    from tests.support.gateway_registry import set_engine as _set_engine

    _set_engine(mock_engine)
    yield mock_engine
    _set_engine(None)


@pytest.fixture
def client(set_engine):
    """FastAPI TestClient with mock engine and auth disabled."""
    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    with TestClient(create_app(), raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(autouse=True)
def _restore_environment():
    """A test that exports to os.environ (serve --uds exports YUNSHU_UDS) must not change the next one's
    world: the random-order pass found test_cli_bind_preflight failing behind such a leak."""
    saved = dict(os.environ)
    yield
    if dict(os.environ) != saved:
        os.environ.clear()
        os.environ.update(saved)


@pytest.fixture(autouse=True)
def _gateway_registry(gateway_registry):  # noqa: F811
    """Each test serves from its own EngineRegistry (tests/support/gateway_registry.py); create_app() returns it."""
    return gateway_registry


@pytest.fixture(autouse=True)
def _restore_mlx_default_device():
    """A test that moves MLX to the CPU must not leave it there: a later test's Metal kernels would then run
    on the CPU (test_lane_linear failed only in suite order this way). A stub mlx.core some tests swap in is
    left alone."""

    def real_mx():
        mx = _sys.modules.get("mlx.core")
        if hasattr(mx, "default_device") and hasattr(mx, "set_default_device"):
            return mx
        return None

    mx = real_mx()
    previous = mx.default_device() if mx is not None else None
    yield
    mx = real_mx()
    if mx is None:
        return
    if previous is None:
        # mlx was first imported during this test; the process default before it was the GPU when there is one
        previous = mx.gpu if mx.metal.is_available() else mx.cpu
    if mx.default_device() != previous:
        mx.set_default_device(previous)


@pytest.fixture(autouse=True)
def _restore_expert_stream_state():
    """``expert_stream.attach`` counted the models that stream experts in a process-global that nothing decremented: a test that attached left
    ``active()`` true for every later test in the worker, and the round driver then ran layer-major (test_round_driver's step-shape tests
    failed only in -n 8 suite order). The module's process-global state is put back after each test; only the attributes that exist are
    touched (the per-model streaming rewrite removes ``_ATTACHED``), and a module not imported yet is left alone."""
    names = ("_ATTACHED", "_RUN", "LAYER_MAJOR")

    def snapshot(es):
        out = {}
        for n in names:
            if hasattr(es, n):
                v = getattr(es, n)
                out[n] = (
                    list(v)
                    if isinstance(v, list)
                    else dict(v)
                    if isinstance(v, dict)
                    else v
                )
        return out

    es = _sys.modules.get("yunshu_engine.expert_stream")
    saved = snapshot(es) if es is not None else None
    yield
    es = _sys.modules.get("yunshu_engine.expert_stream")
    if es is None:
        return
    for n in names:
        if not hasattr(es, n):
            continue
        cur = getattr(es, n)
        want = (
            saved[n]
            if saved is not None and n in saved
            else ([0] if n == "_ATTACHED" else None)
        )
        if isinstance(cur, list) and isinstance(want, list):
            cur[:] = want
        elif isinstance(cur, dict) and isinstance(want, dict):
            cur.clear()
            cur.update(want)
        elif want is not None or n == "_RUN":
            setattr(es, n, want)


@pytest.fixture(autouse=True)
def _isolated_files_store(tmp_path_factory, monkeypatch):
    """Files, batches and their records default to ~/.yunshu/files, which is one directory for every test in a worker
    (HOME is the session's throwaway root). test_route_checks_harness[batches] left an unfinished batch there; the next
    gateway lifespan in that worker resumed it (``batches.start_runner``) against that test's engine: test_custom_route_does_not_drop_tool
    saw the batch's chat call as its own (json_schema None), and faults/test_queue found an anthropic ``msg_`` request
    hung in the tracker. Every test now gets its own empty store."""
    import sys as _s

    monkeypatch.setenv(
        "YUNSHU_FILES_DIR", str(tmp_path_factory.mktemp("files-store") / "files")
    )
    mod = _s.modules.get("yunshu_gateway.files_store")
    if mod is not None:
        mod.reset_store()
    yield
    mod = _s.modules.get("yunshu_gateway.files_store")
    if mod is not None:
        mod.reset_store()


@pytest.fixture(autouse=True)
def _no_gpuq_daemon_outlives_its_test():
    """An in-process ``gpuq.daemon`` loop that keeps running after its test polls the module-global queue dir for the
    rest of the worker's life: test_gpuq_idle (reads per poll) and test_gpuq_hold (picks) failed at random behind
    test_gpuq_m3's thread. Fail the test that leaves one."""
    import threading
    import time as _t

    yield

    def live():
        return [
            t
            for t in threading.enumerate()
            if t.is_alive() and t.name.endswith("(daemon)")
        ]

    for _ in range(100):  # no clock: tests patch time.monotonic process-wide
        if not live():
            break
        _t.sleep(0.05)
    assert not live(), f"a gpuq daemon loop outlived its test: {live()}"


@pytest.fixture(autouse=True)
def _empty_dflash_apc_window_store():
    """The DFlash captured-layer window store is a process-wide cache the memory ledger counts as an owner. Tests that
    run DFlash with APC (test_round_driver_int8_dflash, test_round_driver_dflash) left entries in it, so a later
    test that expects an empty ledger (test_memory_ledger_counters: ``other`` = active - attributed = 10) saw 63 KB
    attributed and ``other`` clamped to 0."""
    yield
    mod = _sys.modules.get("yunshu_engine.blocks.window_store")
    if mod is not None:
        mod.clear()


@pytest.fixture(autouse=True, scope="module")
def _restore_dense_lane_route():
    """The dense-lane attention route (``ragged_kv.set_dense_lane``) is a process-global switch: a module whose tiny
    production model turns it on (test_round_driver_int8_dflash imports the DFlash fixtures but not their module-level
    restore) left it on, and every later bf16 prefill of a one-row KVCache went through the ragged kernel by span, so
    test_apc_manager_e2e's cold != warm tokens depended on which files shared its xdist worker."""
    mod = _sys.modules.get("yunshu_engine.blocks.kv")
    previous = mod._STATE["dense_lane"] if mod is not None else False
    yield
    mod = _sys.modules.get("yunshu_engine.blocks.kv")
    if mod is not None and mod._STATE["dense_lane"] != previous:
        mod.set_dense_lane(previous)


@pytest.fixture(autouse=True)
def _restore_copy_rows():
    """How many rows a prompt-copy round may use is process-wide, set by each Qwen3.5 load for its own geometry (8 rows, or 0
    with copy rounds switched off). A later test of a tiny model then took narrow copy windows or none."""
    yield
    mod = _sys.modules.get("yunshu_engine.arch.qwen35.mtp_lane")
    if mod is not None:
        mod._STATE["copy_rows"] = 32


@pytest.fixture(autouse=True, scope="module")
def _restore_prefill_kernel_switches():
    """``GDNWindowRecurrence.install()`` (test_kld_capture_driver, test_round_driver, test_packed_tree_verify, ...) leaves the GDN
    prefill kernel switch ``enabled`` on for the rest of the process, so a later module's long prefill chunks went through
    ``mx.fast.gated_delta_update`` by span while its cold run took another cut: test_apc_manager_e2e's cold != cached tokens
    depended on which files shared its xdist worker. The switches are restored to their pre-module values."""
    gp = _sys.modules.get("yunshu_engine.kernels.gdn_prefill")
    keys = ("enabled",)
    previous = {k: gp._STATE[k] for k in keys} if gp is not None else None
    yield
    gp = _sys.modules.get("yunshu_engine.kernels.gdn_prefill")
    if gp is not None:
        for k in keys:
            gp._STATE[k] = previous[k] if previous is not None else False


@pytest.fixture(autouse=True)
def _restore_nax_prefill_switch():
    """``nax_prefill._enabled`` is a process-global: a test (or a script it imports, test_nax_census once) that turns it on left every later
    prefill in the worker on NAX, so cold / hit / solo / beside runs of other files compared different arithmetic."""
    mod = _sys.modules.get("yunshu_engine.kernels.nax_prefill")
    previous = mod._enabled if mod is not None else False
    yield
    mod = _sys.modules.get("yunshu_engine.kernels.nax_prefill")
    if mod is not None and mod._enabled != previous:
        mod._enabled = previous


@pytest.fixture(autouse=True)
def _family_scope_state_is_per_test():
    """Per-family kernel state (kernels/scope.py) written by one test (a load path inside a family scope) must not make the
    next test look like a multi-family process: with several families a switch is written to the family only, so a test
    reading the module value would see a stale one."""
    scope = _sys.modules.get("yunshu_engine.kernels.scope")
    if scope is not None:
        scope.reset()
    yield
    scope = _sys.modules.get("yunshu_engine.kernels.scope")
    if scope is not None:
        scope.reset()


@pytest.fixture(autouse=True)
def _yunshu_loggers_inherit_levels():
    """Each test starts with the yunshu_* package loggers at NOTSET, so ``caplog.at_level(DEBUG)`` reaches them: an earlier
    import or test that configured them (the gateway sets yunshu_engine to INFO) made caplog miss DEBUG lines in
    suite order only (test_shortdecode_probe, test_vlm_next_turn). Their levels are restored afterwards."""
    import logging

    loggers = [
        lg
        for name, lg in logging.root.manager.loggerDict.items()
        # package loggers only: "yunshu.audit" is INFO by design from import time and must keep it
        if name.startswith("yunshu_") and isinstance(lg, logging.Logger)
    ]
    saved = [(lg, lg.level) for lg in loggers]
    for lg in loggers:
        lg.setLevel(logging.NOTSET)
    yield
    for lg, level in saved:
        lg.setLevel(level)


# fullcmp / tfbench harness markers (by file, so the harness test files stay untouched):
# fullcmp_e2e = the end-to-end chains (11-30 min each: planner -> wrapper -> real tfbench against the
# stub -> audit); fullcmp_quick = every other fullcmp / tfbench unit file, the fast regression subset
# (`pytest -m fullcmp_quick`, under 2 minutes).
_FULLCMP_QUICK_FILES = ("test_fullcmp_", "test_tfbench_fullcmp")
_FULLCMP_E2E_TIMEOUT_S = 3600  # the longest documented chain is 30 min


# Tests that validate the REAL full-comparison run (census.json, pin files, manifest, installed
# binaries and venvs under the build volume). They cannot run anywhere but the benchmark machine
# (a CI runner or a laptop has none of it), so they skip when the run dir is absent. The e2e chains
# need it too (every file named test_fullcmp_e2e*). Listed in docs/guides/FULLCOMPARE.md section 7:
# on the benchmark machine none of these may be skipped (the harness preflight counts the skips).
_NEEDS_BENCH_MACHINE = frozenset(
    {
        "test_fullcmp_audit_manifest.py::test_build_manifest_cells_pins_and_phases",
        "test_fullcmp_audit_manifest.py::test_duplicate_cell_stops_the_build",
        "test_fullcmp_audit_manifest.py::test_rep_decision_per_cell_reaches_the_audit_rule",
        "test_fullcmp_batch_smoke_reps.py::test_smoke_batch_is_a_valid_batch_choice_and_dry_runs",
        "test_fullcmp_batch_smoke_reps.py::test_unknown_engine_id_is_refused_not_silently_empty",
        "test_fullcmp_engine_tables.py::test_check_all_returns_every_miss_at_once",
        "test_fullcmp_engine_tables.py::test_every_manifest_engine_has_a_complete_pin",
        "test_fullcmp_engine_tables.py::test_every_manifest_engine_resolves_every_table",
        "test_fullcmp_engine_tables.py::test_runner_refuses_on_a_miss_before_any_job",
        "test_fullcmp_engine_tables.py::test_unresolved_is_a_note_not_a_miss",
        "test_fullcmp_pin_per_engine.py::test_cell_env_carries_the_engines_own_tree",
        "test_fullcmp_pin_per_engine.py::test_dev0_cell_still_validates_against_dev0",
        "test_fullcmp_pin_per_engine.py::test_dev0_tree_is_refused_for_the_pb2_engine",
        "test_fullcmp_pin_per_engine.py::test_engine_pin_routes_the_env_per_engine",
        "test_fullcmp_pin_per_engine.py::test_pb2_cell_validates_against_the_pb2_tree_and_venv",
        "test_fullcmp_pins.py::test_every_census_engine_has_a_pin",
        "test_fullcmp_pins.py::test_install_paths_carry_the_pinned_version",
        "test_fullcmp_pins.py::test_missing_binary_leaves_the_digest_empty",
        "test_fullcmp_pins.py::test_pinned_binary_is_the_launched_file_not_the_archive",
        "test_fullcmp_pins.py::test_unestablished_engaged_modes_fail_closed",
        "test_fullcmp_pins.py::test_unsupported_engines_have_no_digest_and_say_why",
        "test_fullcmp_pins.py::test_yunshu_pin_is_dflash_with_the_engaged_line_and_uv_lock",
        "test_fullcmp_profile_rep.py::test_audit_manifest_reps_follow_the_rows_not_a_constant",
        "test_fullcmp_run.py::test_a_cell_flagged_twice_fails_the_batch",
        "test_fullcmp_run.py::test_a_quiet_flagged_cell_is_superseded_and_rerun_in_its_slot",
        "test_fullcmp_run.py::test_allow_foreign_overrides_refusal",
        "test_fullcmp_run.py::test_audit_manifest_carries_census_pins_for_every_engine",
        "test_fullcmp_run.py::test_audit_manifest_names_the_profile_required_engines",
        "test_fullcmp_run.py::test_cells_filter_selects_only_matching_cells_and_refuses_an_empty_match",
        "test_fullcmp_run.py::test_dry_run_touches_no_gpu_or_queue",
        "test_fullcmp_run.py::test_full_run_queues_rep3_for_flagged_cells_and_fails_on_bad_job",
        "test_fullcmp_run.py::test_plan_batch_profile_only_has_only_profile_jobs",
        "test_fullcmp_run.py::test_profile_only_dry_run_prints_only_profile_jobs",
        "test_fullcmp_run.py::test_profile_only_needs_profile_rep_and_engines",
        "test_fullcmp_run.py::test_profile_only_run_skips_the_audit_reps_and_requeues",
        "test_fullcmp_run_quiet.py::test_busy_host_refuses_the_batch_before_anything_is_submitted",
        "test_fullcmp_snapshot.py::test_driver_main_skips_pre_submit_inside_a_test_run",
        "test_fullcmp_submit_argv.py::test_driver_audit_manifest_has_a_pin_for_every_batch_engine",
        "test_fullcmp_submit_argv.py::test_every_b1_submit_argv_passes_gpuq_preflight",
        "test_fullcmp_submit_argv.py::test_every_cell_carries_the_run_id_and_its_manifest_group",
        "test_fullcmp_submit_argv.py::test_gate_is_a_step_inside_the_wrapper_not_the_argv",
        "test_fullcmp_submit_argv.py::test_self_check_is_clean_for_every_b1_job",
        "test_fullcmp_submit_argv.py::test_submit_argv_never_names_the_main_checkout",
        "test_fullcmp_yunshu_pb2.py::test_both_yunshu_pins_record_their_package_versions_and_differences_are_footnoted",
        "test_fullcmp_yunshu_pb2.py::test_each_pinned_venv_still_holds_the_packages_its_pin_recorded",
        "test_fullcmp_yunshu_pb2.py::test_pb2_pin_resolves_with_the_census_and_is_its_own_tree",
        "test_fullcmp_yunshu_pb2.py::test_preview_has_its_own_pin_file_and_the_dev0_tree_is_refused_for_it",
    }
)


def _fullcmp_e2e_requested(config) -> bool:
    """The census chains run only when asked for: the marker expression names them, or the environment flag is set."""
    return "fullcmp_e2e" in (
        config.getoption("-m", default="") or ""
    ) or os.environ.get("YUNSHU_TEST_FULLCMP_E2E") not in (None, "", "0")


def pytest_collection_modifyitems(config, items):
    # MS-153: every test carries exactly one tier marker (cpu / mlx / e2e / gpu), decided per file by tests/support/tiers.py
    from tests.support import tiers

    for item in items:
        if str(item.fspath).startswith(_UNIT_DIR):
            item.add_marker(getattr(pytest.mark, tiers.tier_of(str(item.fspath))))
    # a machine without the census is not the bench machine: these tests skip there, with the missing path named. A machine WITH the
    # census is the bench machine: a pinned tree or venv that is gone there fails the tests (never a silent skip); rebuild it with
    # scripts/dev/fullcmp_pin_venv.py build <pin.json>
    missing = bench_missing()
    machine = missing is None
    m5_items = [item for item in items if item.get_closest_marker("m5_gpu")]
    if m5_items and not m5_gpu_run_here():
        for item in m5_items:
            item.add_marker(
                pytest.mark.skip(
                    reason="needs an M5-class GPU (MetalPerformancePrimitives tensor ops, M5 kernel numerics); "
                    "set YUNSHU_TEST_M5_GPU=1 to force; GPU tests run only inside a gpuq job"
                    if inside_gpuq()
                    else "m5_gpu tests run only inside a gpuq job (gpuq submit/run -- pytest ...)"
                )
            )
    for item in items:
        name = os.path.basename(str(item.fspath))
        if not name.startswith(_FULLCMP_QUICK_FILES):
            continue
        is_e2e = name.startswith("test_fullcmp_e2e")
        if is_e2e:
            item.add_marker(pytest.mark.fullcmp_e2e)
            if machine and not _fullcmp_e2e_requested(config):
                # one chain is a named census (11-30 min a test, about 2 h in all): a broad `pytest tests/unit` on the bench machine must not start it by being collected
                # (a mistaken full census held the helper's M3 lock for 2 h). Ask for it: `-m fullcmp_e2e` or YUNSHU_TEST_FULLCMP_E2E=1.
                item.add_marker(
                    pytest.mark.skip(
                        reason="a named census chain (about 2 h in all): run it with -m fullcmp_e2e or YUNSHU_TEST_FULLCMP_E2E=1"
                    )
                )
            # one chain runs 11-30 min; the default per-test cap would kill it
            item.add_marker(pytest.mark.timeout(_FULLCMP_E2E_TIMEOUT_S))
        else:
            item.add_marker(pytest.mark.fullcmp_quick)
        base = f"{name}::{item.originalname}"
        if (
            not machine
            and (is_e2e or base in _NEEDS_BENCH_MACHINE)
            and os.path.isfile(CENSUS)
        ):
            item.add_marker(pytest.mark.usefixtures("_bench_pins_missing"))
        elif not machine and (is_e2e or base in _NEEDS_BENCH_MACHINE):
            item.add_marker(
                pytest.mark.skip(
                    reason="needs the benchmark machine's fullcmp-1103 run dir "
                    f"(census, pins, pinned trees and venvs); missing: {missing}; "
                    "see docs/guides/FULLCOMPARE.md section 7"
                )
            )


@pytest.fixture
def _bench_pins_missing():
    pytest.fail(
        f"this is the benchmark machine (census present) but a pinned tree or venv is missing: {bench_missing()}; "
        "rebuild with scripts/dev/fullcmp_pin_venv.py build <pin.json> (docs/guides/FULLCOMPARE.md section 7)",
        pytrace=False,
    )


_DRIVER_COPIES = None


def _track_driver_copies():
    """Remember every module object built from fullcmp_run.py, whatever name a test gives it (a test may
    hold a copy that is not in sys.modules). Scanning gc.get_objects() for them in two autouse fixtures
    cost 0.1-0.3 s per test as the worker's heap grew (80% of the suite's wall time: 3600 of 4400 s)."""
    import importlib._bootstrap as _boot
    import importlib.util as _iu
    import weakref

    global _DRIVER_COPIES
    _DRIVER_COPIES = weakref.WeakSet()
    original = _iu.module_from_spec

    def module_from_spec(spec):
        mod = original(spec)
        if str(getattr(spec, "origin", "") or "").endswith("fullcmp_run.py"):
            _DRIVER_COPIES.add(mod)
        return mod

    # the import system calls the _bootstrap one, importlib.util re-exports it: patch both
    _boot.module_from_spec = module_from_spec
    _iu.module_from_spec = module_from_spec


_track_driver_copies()


def _loaded_driver_modules():
    """Every loaded copy of fullcmp_run.py under any name: those in sys.modules plus the tracked copies."""
    found = []
    seen = set()
    for o in [*list(_sys.modules.values()), *list(_DRIVER_COPIES)]:
        try:
            if id(o) not in seen and str(getattr(o, "__file__", "") or "").endswith(
                "fullcmp_run.py"
            ):
                seen.add(id(o))
                found.append(o)
        except ReferenceError:
            continue
    return found


@pytest.fixture(autouse=True)
def _driver_harness_snapshot_stub(request, monkeypatch):
    """The fullcmp driver snapshots its harness at HEAD and runs the pre-submit subset before a
    batch (fullcmp_run.main). Unit tests call main() from a worktree or from a snapshot (no .git):
    they stub only those two steps, so the snapshot's own tests run without git. test_fullcmp_snapshot
    exercises the real snapshot code and is not stubbed."""
    if request.node.fspath.basename == "test_fullcmp_snapshot.py":
        return
    for mod in _loaded_driver_modules():
        if not hasattr(mod, "snapshot_harness") or not hasattr(
            mod, "pre_submit_checks"
        ):
            continue
        root = mod.REPO_ROOT
        monkeypatch.setattr(
            mod, "snapshot_harness", lambda work, repo=None, _r=root: _r
        )
        monkeypatch.setattr(mod, "use_harness", lambda root: None)
        monkeypatch.setattr(mod, "pre_submit_checks", lambda root, repo=None: "")


# Unit tests never run the driver's pre-submit (it runs a pytest subset: a recursion if a test
# that calls the driver ran it again). Inherited by the driver's subprocesses too.
_sys.modules.setdefault("_fullcmp_presubmit_guard", None)
_os.environ.setdefault("TFB_PRESUBMIT_SKIP", "1")


@pytest.fixture(autouse=True)
def _fullcmp_driver_sandbox(request, monkeypatch, tmp_path_factory):
    """A test that loads the fullcmp driver never reaches the real GPU queue or the real result roots
    (2026-11-04: a unit test submitted five real jobs). Every loaded driver copy gets tmp paths and a
    fake gpuq that only logs its argv; GPUQ_DIR points at tmp, so the driver's own refusal also holds."""
    drivers = [o for o in _loaded_driver_modules() if hasattr(o, "GPUQ")]
    if not drivers:
        return
    sandbox = tmp_path_factory.mktemp("driver-sandbox")  # not the test's tmp_path
    for d in ("gpuq", "wrap", "raw", "home", "tfout", "audit", "quiet", "preflight"):
        (sandbox / d).mkdir(parents=True, exist_ok=True)
    fake = sandbox / "fake_gpuq.sh"
    fake.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> {sandbox / "submits.log"}\n'
        'case "$1" in submit) echo fake-job-$$ ;; esac\n'
        "exit 0\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("GPUQ_DIR", str(sandbox / "gpuq"))
    for mod in drivers:
        monkeypatch.setattr(mod, "GPUQ", str(fake))
        monkeypatch.setattr(mod, "GPUQ_DIR_DEFAULT", str(sandbox / "gpuq"))
        monkeypatch.setattr(mod, "WRAP_ROOT", sandbox / "wrap")
        monkeypatch.setattr(mod, "RAW_ROOT", sandbox / "raw")
        monkeypatch.setattr(mod, "HOME_ROOT", sandbox / "home")
        monkeypatch.setattr(mod, "TFOUT_ROOT", sandbox / "tfout")
        monkeypatch.setattr(mod, "AUDIT_DIR", sandbox / "audit")
        monkeypatch.setattr(mod, "QUIET_DIR", sandbox / "quiet")
        monkeypatch.setattr(mod, "PREFLIGHT_DIR", sandbox / "preflight")


from yunshu_verify.paths import GPUQ_DIR_DEFAULT as _REAL_QUEUE  # noqa: E402


@pytest.fixture(autouse=True)
def _real_paths_sandbox(tmp_path_factory, monkeypatch):
    """Every unit test: the GPU queue dir, telemetry dir, quiet dir and the Yunshu result output go to
    tmp, and a call to gpuq while GPUQ_DIR is the real queue is refused (a test must not submit real
    jobs or write real raw files). Tests that point GPUQ_DIR at their own tmp dir are unaffected."""
    # its own tmp dir, not the test's tmp_path: tests that list or size their tmp_path must not see it
    box = tmp_path_factory.mktemp("real-paths-sandbox")
    for d in ("gpuq", "telemetry", "quiet", "out", "home"):
        (box / d).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("GPUQ_DIR", str(box / "gpuq"))
    monkeypatch.setenv("GPUQ_MACHINE_LOCK", str(box / "gpuq-machine.lock"))
    monkeypatch.setenv("TFB_TELEMETRY_DIR", str(box / "telemetry"))
    monkeypatch.setenv("TFB_OUT", str(box / "out"))
    monkeypatch.setenv("QUIET_DIR", str(box / "quiet"))
    import subprocess as _sp

    real_run, real_popen = _sp.run, _sp.Popen

    def _argv0(args):
        a = args[0] if isinstance(args, (list, tuple)) and args else args
        return str(a) if a is not None else ""

    def _guard(args):
        argv = list(args) if isinstance(args, (list, tuple)) else [str(args)]
        if argv and argv[0].endswith("gpuq") and "fake" not in argv[0]:
            gdir = os.environ.get("GPUQ_DIR", "")
            if os.path.realpath(gdir) == os.path.realpath(_REAL_QUEUE):
                raise RuntimeError(
                    f"sandbox: a test tried gpuq {argv[1:3]} on the real queue"
                )

    def run(args, *a, **k):
        _guard(args)
        return real_run(args, *a, **k)

    class GuardedPopen(real_popen):
        def __init__(self, args, *a, **k):
            _guard(args)
            super().__init__(args, *a, **k)

    monkeypatch.setattr(_sp, "run", run)
    monkeypatch.setattr(_sp, "Popen", GuardedPopen)


@pytest.fixture(scope="module", autouse=True)
def _fullcmp_e2e_harness_stand_in(request):
    """The fullcmp e2e chains run tfbench from the live worktree (no snapshot), so the cell header has
    no harness_commit and the audit's harness_identity guard fails. The stand-in is this worktree's
    HEAD and tree: cell_env reads fullcmp_run.HARNESS_COMMIT / HARNESS_TREE at call time. Every loaded
    copy of the driver is set (a test may load it under another name). Real runs get the values from
    use_harness(snapshot); the guard itself is unchanged (test_fullcmp_audit covers a real header
    without harness_commit)."""
    name = request.node.fspath.basename
    if not name.startswith("test_fullcmp_e2e"):
        yield
        return
    import subprocess as _sp

    root = str(
        _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    )
    head = _sp.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    tree = _sp.run(
        ["git", "rev-parse", "HEAD^{tree}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    mp = pytest.MonkeyPatch()
    for mod in _loaded_driver_modules():
        if hasattr(mod, "HARNESS_COMMIT"):
            mp.setattr(mod, "HARNESS_COMMIT", head)
            mp.setattr(mod, "HARNESS_TREE", tree)
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def family_providers():
    """Register the family kernels the shared modules read through providers, the way the family's LoadHooks do at
    load (the shared code fails loudly when none is registered). Registration only; nothing is patched. Autouse:
    a test that monkeypatches a provider away restores the registered one, so test order cannot leave it empty
    (test_window_ssm failed after test_window_rows did exactly that)."""
    try:
        from yunshu_engine.arch.qwen4.family import qwen4_first_module
    except ImportError:  # no MLX stack in this environment: nothing to register
        yield
        return
    from yunshu_engine.arch.qwen35 import tree_verify
    from yunshu_engine.blocks import linear as shared_linear
    from yunshu_engine.kernels import int8_tile, lane_virtual
    from yunshu_engine.kernels.omlx import row_exact_qmv

    shared_linear.register_quantized_linear(row_exact_qmv.quantized_linear)
    int8_tile.register_tree_verify(tree_verify)
    lane_virtual.register_qwen4_first_module(qwen4_first_module)
    yield


@pytest.fixture(autouse=True)
def _verify_server_ports_per_worker(request, monkeypatch):
    """Verification-tool tests that start stand-in servers never take a bench port (18990-18999) and never share a range with another xdist worker:
    the 7 reserved ports run out under ``-n 8``, and a loser that waited on another worker's stand-in is exactly the readiness bug that the
    port-ownership check in ``Server.wait_ready`` now catches (so without this the tests starve each other)."""
    if (
        not request.node.nodeid.split("::")[0]
        .rsplit("/", 1)[-1]
        .startswith("test_verify")
    ):
        return
    import os

    from yunshu_verify import serverlaunch

    worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    n = int("".join(c for c in worker if c.isdigit()) or 0)
    base = 47000 + 100 * n
    monkeypatch.setattr(serverlaunch, "PORTS", range(base, base + 100))


@pytest.fixture(autouse=True)
def _restore_gdn_prefill_state():
    """``gdn_prefill._patch_kernel(chunked=False)`` (a Flash-Next install) writes the process-global ``_STATE["chunked"]`` and nothing put it back: a
    later test read the plan's kernel id as ``gdn-step-split-v1`` instead of ``gdn-chunked-pad64-v1`` (test_vlm_apc_gate's split-prefill namespace
    test failed only in -n 8 suite order). The module's state and the family scope's base are restored after each test."""
    import sys

    gp = sys.modules.get("yunshu_engine.kernels.gdn_prefill")
    sc = sys.modules.get("yunshu_engine.kernels.scope")
    saved = dict(gp._STATE) if gp is not None else None
    base = dict(sc._BASE) if sc is not None else None
    yield
    gp = sys.modules.get("yunshu_engine.kernels.gdn_prefill")
    if gp is not None:
        gp._STATE.clear()
        gp._STATE.update(
            saved
            if saved is not None
            else {"installed": False, "enabled": False, "chunked": True, "bypass": 0}
        )
    sc = sys.modules.get("yunshu_engine.kernels.scope")
    if sc is not None and base is not None:
        sc._BASE.clear()
        sc._BASE.update(base)


@pytest.fixture(autouse=True)
def _no_submit_time_interpreter_check(monkeypatch):
    """yunshu-verify refuses to submit when its interpreter cannot import mlx_vlm / mlx_lm; a CPU-only box (the M3 run) runs the CLI's own refusal and
    argument tests without them, so the check is off for every test except test_verify_interpreter, which turns it on."""
    from yunshu_verify import interpreter

    monkeypatch.setattr(interpreter, "check_enabled", False)


_GATEWAY_GUARDED = (
    "yunshu_gateway.routers.chat",
    "yunshu_gateway.routers.anthropic",
    "yunshu_gateway.routers.responses",
    "yunshu_gateway.routers.completions",
    "yunshu_gateway.routers.ollama",
    "yunshu_gateway.middleware.metrics",
)
_GATEWAY_BASELINE: dict[str, dict] = {}


@pytest.fixture(autouse=True)
def _gateway_baseline():
    """Snapshot the functions of the guarded gateway modules once per worker, before the first test touches them (the check is in
    ``pytest_runtest_teardown``: it must run after monkeypatch has undone itself, and a fixture's teardown can come before that)."""
    import importlib
    import types

    if not _GATEWAY_BASELINE:
        for name in _GATEWAY_GUARDED:
            try:
                mod = importlib.import_module(name)
            except Exception:  # noqa: BLE001 - a CPU-only box without the gateway extras
                continue
            _GATEWAY_BASELINE[name] = {
                "__module__": mod,
                **{
                    k: v
                    for k, v in vars(mod).items()
                    if isinstance(v, (types.FunctionType, type))
                },
            }


def _gateway_leaks(item) -> list[str]:
    """A bare ``router._record_metrics = fake`` / ``ollama._client = fake`` in a test outlives it: every later test on that xdist worker runs
    against the fake (11-24: test_single_metrics_store counters never moved, test_api_keys_loopback saw a client without the internal header,
    only in a full ``-n 12`` run). Replaced functions are put back and named, so the leaking test fails and the next one is clean."""
    leaked = []
    defs = item._fixtureinfo.name2fixturedefs
    if any(defs.get(n) and defs[n][-1].scope != "function" for n in item.fixturenames):
        # a module / session fixture's own patch is still active: not a leak of this test
        return leaked
    for name, base in _GATEWAY_BASELINE.items():
        mod = _sys.modules.get(name)
        if mod is None or mod is not base["__module__"]:
            # a test re-imported the module: its functions are new objects, not a leak
            continue
        for k, v in base.items():
            if k != "__module__" and getattr(mod, k, v) is not v:
                leaked.append(f"{name}.{k} (now {getattr(mod, k, None)!r})")
                setattr(mod, k, v)
    return leaked


_UNIT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_SKIP_BUDGET_FILE = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)), "skip_budget.txt"
)
# the hosted macOS runner (a VM: no NAX / lane / tile kernels, ~5 GiB of Metal, wall-clock tests off) skips far more than
# the M3; v0.1.8's third release run skipped 946 with every test green and failed only on the M3 budget
_RUNNER_SKIP_BUDGET_FILE = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)), "skip_budget_runner.txt"
)
# a run that collected fewer tests is a selection (a file, -k, m3fast), not the gate
_FULL_SUITE_MIN_TESTS = 15000


def skip_budget_verdict(
    ran: int, skipped: int, has_mlx: bool, budget: int
) -> tuple[str | None, bool]:
    """(message, fail) of the full-suite skip budget; a selection (fewer than ``_FULL_SUITE_MIN_TESTS`` tests) is never judged."""
    if ran < _FULL_SUITE_MIN_TESTS:
        return None, False
    if not has_mlx:
        return (
            f"SKIP BUDGET: this host has no MLX, {skipped} tests skipped: NOT a valid gate run (use the M3)",
            False,
        )
    if skipped > budget:
        return (
            f"SKIP BUDGET EXCEEDED: {skipped} skipped, budget {budget} (tests/unit/skip_budget.txt)",
            True,
        )
    if skipped < budget:
        return (
            f"skip budget: {skipped} skipped, budget {budget}: lower tests/unit/skip_budget.txt",
            False,
        )
    return None, False


def pytest_sessionfinish(session, exitstatus):
    """Skip budget of the full suite. An MLX-less host (CI) skips the whole round-driver / engine suite through module-level importorskip and still
    reports a green run; a full run on a host WITH MLX (the M3) must skip no more than ``skip_budget.txt`` (lower it when skips are removed, raise it
    only with a reason in the commit). An MLX-less full run says loudly that it is not a gate."""
    import importlib.util

    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None:
        return
    if _os.environ.get("CI_LOCAL") == "1":
        return  # scripts/dev/ci-local hides the machine's volumes and judges its skips against scripts/dev/ci_skip_baseline.json
    stats = reporter.stats
    ran = sum(
        len(stats.get(k, []))
        for k in ("passed", "failed", "skipped", "error", "xfailed", "xpassed")
    )
    budget_file = (
        _RUNNER_SKIP_BUDGET_FILE
        if _os.environ.get("GITHUB_ACTIONS")
        else _SKIP_BUDGET_FILE
    )
    with open(budget_file) as f:
        budget = int(f.read().split()[0])
    message, fail = skip_budget_verdict(
        ran,
        len(stats.get("skipped", [])),
        importlib.util.find_spec("mlx") is not None,
        budget,
    )
    if message:
        reporter.write_line(message, red=fail)
    if fail and session.exitstatus == 0:
        session.exitstatus = 1


_STDOUT_WRITER_THREADS = ("tfbench-heartbeat", "verify-heartbeat")


@pytest.fixture(autouse=True)
def _no_leaked_stdout_writers():
    """A test must not leave a thread or a logging handler that prints to stdout: under xdist the next test on the worker captures it
    (test_verify_m3sweep's dry-run read 'heartbeat 90s phase=part-decode' ahead of its JSON, because tfbench.main() ran in a test and its
    heartbeat thread beat on). Names the heartbeat threads of tfbench and the verify runner; any root-logger StreamHandler on stdout."""
    import logging
    import sys
    import threading

    before = set(threading.enumerate())
    handlers = set(logging.getLogger().handlers)
    yield
    alive = [
        t.name
        for t in threading.enumerate()
        if t not in before and t.is_alive() and t.name in _STDOUT_WRITER_THREADS
    ]
    assert not alive, f"the test left stdout-writing threads running: {alive}"
    leaked = [
        h
        for h in logging.getLogger().handlers
        if h not in handlers
        and isinstance(h, logging.StreamHandler)
        and getattr(h, "stream", None) in (sys.stdout, sys.__stdout__)
    ]
    assert not leaked, (
        f"the test left a root-logger handler writing to stdout: {leaked}"
    )


@pytest.fixture(autouse=True)
def _files_store_ignores_the_host_disk_reserve(request, monkeypatch):
    """The Files store refuses a write that would take the disk under the cache free-space reserve; a test machine
    with little free space must not fail unrelated tests. test_files_store_quota drives the real check."""
    if request.module.__name__.endswith("test_files_store_quota"):
        return
    from yunshu_gateway import files_store

    monkeypatch.setattr(
        files_store.FileStore, "_below_reserve", lambda self, incoming: False
    )


@pytest.fixture(autouse=True)
def _omlx_decode_flag_latch_reset():
    """omlx_decode.refresh_enabled() latches the flag per forward pass; a test must not see another's."""
    import sys

    module = sys.modules.get("yunshu_engine.arch.qwen4.kernels.omlx_decode")
    if module is not None:
        module._ENABLED = None
    yield
    module = sys.modules.get("yunshu_engine.arch.qwen4.kernels.omlx_decode")
    if module is not None:
        module._ENABLED = None


@pytest.fixture(scope="session")
def fullcmp_head_pin(tmp_path_factory):
    """A real, run-owned HEAD checkout replaces machine-specific pin paths in harness tests."""
    import json
    import shlex
    import subprocess
    import tomllib
    from pathlib import Path

    from tests.support.harness_path import use_harness

    use_harness()
    import fullcmp_checkout as checkout

    repo = Path(__file__).resolve().parents[2]
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    root = tmp_path_factory.mktemp("fullcmp-head")
    with checkout.Checkouts(repo, root) as trees:
        tree = trees.checkout(sha)
        venv = root / "venv"
        (venv / "bin").mkdir(parents=True)
        python = venv / "bin" / "python"
        python.write_text("#!/bin/sh\nexec " + shlex.quote(_sys.executable) + ' "$@"\n')
        python.chmod(0o755)
        (venv / "bin" / "yunshu").write_text("#!/bin/sh\nexit 1\n")
        # The HTTP stub never loads these files; provenance still needs a model-shaped fixture.
        tf_model = root / "models" / "TensorFold" / "Qwen3.8-27B-MLX-4bit"
        tf_model.mkdir(parents=True)
        (tf_model / "config.json").write_text(
            json.dumps({"quantization": {"bits": 4, "group_size": 64}})
        )
        for index in range(1, 4):
            (tf_model / f"model-{index:05d}-of-00003.safetensors").touch()
        from yunshu_verify import paths as host

        flagship = root / "models" / "Jundot" / "Qwen3.8-27B-oQ4e-mtp"
        flagship.parent.mkdir(parents=True)
        flagship.symlink_to(host.FLAGSHIP_MODEL, target_is_directory=True)
        src = str(tree / "python")
        pin_path = root / "pin.json"
        pin = {
            "sha": sha,
            "version": "0.1.8.dev4",
            "worktree": str(tree),
            "venv": str(venv),
            "python_executable": str(python),
            "launch": {
                "harness_env": {
                    "TFB_YUNSHU_BIN": str(venv / "bin/yunshu"),
                    "TFB_YUNSHU_SRC": src,
                    "PYTHONPATH": src,
                }
            },
            "_pin_path": str(pin_path),
        }
        pin_path.write_text(json.dumps(pin))
        e2e_pin = root / "e2e-pin.json"
        with (tree / "pyproject.toml").open("rb") as project:
            pin["version"] = tomllib.load(project)["project"]["version"]
        pin["_pin_path"] = str(e2e_pin)
        e2e_pin.write_text(json.dumps(pin))
        yield pin_path


@pytest.fixture(scope="module", autouse=True)
def _fullcmp_head_pins(request):
    name = request.node.path.name
    if not (
        name.startswith("test_fullcmp_e2e")
        or name.startswith("test_fullcmp_run")
        or name
        in {
            "test_fullcmp_engine_tables.py",
            "test_fullcmp_batch_smoke_reps.py",
            "test_fullcmp_submit_argv.py",
        }
    ):
        yield
        return
    import fullcmp_provenance as provenance
    import fullcmp_run as runner

    monkeypatch = pytest.MonkeyPatch()
    path = request.getfixturevalue("fullcmp_head_pin")
    if name.startswith("test_fullcmp_e2e"):
        path = path.with_name("e2e-pin.json")
    for pin_attr in ("PIN_PATH", "PB2_PIN_PATH", "NEXT_PIN_PATH"):
        monkeypatch.setattr(provenance, pin_attr, path)
    # Collection can replace sys.modules["fullcmp_run"] after a test module has
    # imported it. Bind the actual module used by the test as well.
    runners = {runner}
    for attr in ("fr", "frun", "run"):
        candidate = getattr(request.module, attr, None)
        if hasattr(candidate, "PIN_PATH"):
            runners.add(candidate)
    for target in runners:
        monkeypatch.setattr(target, "PIN_PATH", path)
        if name.startswith("test_fullcmp_e2e"):
            monkeypatch.setattr(
                target, "HARNESS_PY", str(path.parent / "venv" / "bin" / "python")
            )
    monkeypatch.setenv("TFB_YUNSHU_PIN", str(path))
    if name.startswith("test_fullcmp_e2e"):
        monkeypatch.setenv("YV_MODELS_PRIMARY", str(path.parent / "models"))
        monkeypatch.setenv("YV_FLAGSHIP_MODEL", runner.MODEL_PATH)
    monkeypatch.setenv("TFB_RELEASE_DATE", "2026-11-24")
    yield
    monkeypatch.undo()
