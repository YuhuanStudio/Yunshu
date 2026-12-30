"""CPU: the memory probe is remembered per checkpoint and limits, and a load beside running replies measures when idle."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from yunshu_engine import probe_memo
from yunshu_engine.engine import Engine
from yunshu_engine.kernels import gpu_probe
from yunshu_engine.memory_admission import PREFILL_STEP, unmeasured_workspace

CONFIG = {
    "model_type": "qwen3_5",
    "hidden_size": 2816,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "num_hidden_layers": 4,
}


@pytest.fixture(autouse=True)
def certs(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_probe, "_cert_file", lambda: tmp_path / "certs.json")
    monkeypatch.setattr(
        gpu_probe, "caps", lambda: SimpleNamespace(fingerprint=lambda: "g17")
    )


def test_a_stored_result_is_found_under_the_same_limits_only(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    path = str(tmp_path)
    key = probe_memo.name(path, memory=64, kind="packed")
    assert probe_memo.recall(key) is None
    probe_memo.store(key, (65536, 0, 0), (2_300_000_000, 17612))
    assert probe_memo.recall(key) is None  # one measurement is not enough
    probe_memo.store(key, (65000, 0, 0), (2_200_000_000, 19000))
    assert probe_memo.recall(key) == ((65536, 0, 0), (2_300_000_000, 19000), 0)
    assert probe_memo.recall(probe_memo.name(path, memory=128, kind="packed")) is None


def test_workspace_probe_uses_the_span_that_admission_normalizes(tmp_path, monkeypatch):
    from yunshu_engine import memory_admission
    from yunshu_engine.round_driver import generic
    from yunshu_engine.round_driver import layer as layers

    eng, _ = _engine(tmp_path, monkeypatch, beside=False)
    monkeypatch.delattr(eng, "_probe_memory")
    eng._model = object()
    monkeypatch.setattr(layers, "language_model", lambda _: object())
    monkeypatch.setattr(
        layers,
        "build_layer",
        lambda *a, **k: SimpleNamespace(state=SimpleNamespace(prefill_only=None)),
    )
    monkeypatch.setattr(generic, "measure_cache_cost", lambda *a, **k: (16, 0, 0))
    spans = []
    monkeypatch.setattr(
        generic,
        "measure_prefill_workspace",
        lambda lm, *, step, between: spans.append(step) or (step * 100, 0),
    )
    before = eng._probe_key(True, None)
    monkeypatch.setattr(memory_admission, "PREFILL_STEP", 64)
    assert eng._probe_key(True, None) != before
    assert eng._probe_memory(True, None) == ((16, 0, 0), (6400, 0))
    assert spans == [64]


def test_a_changed_setting_that_touches_the_prefill_makes_another_name(
    tmp_path, monkeypatch
):
    path = str(tmp_path)
    before = probe_memo.name(path)
    monkeypatch.setenv("YUNSHU_MLX_INT8_QMM", "on")
    assert probe_memo.name(path) != before
    monkeypatch.delenv("YUNSHU_MLX_INT8_QMM")
    monkeypatch.setenv("YUNSHU_PORT", "18999")
    assert probe_memo.name(path) == before


@pytest.mark.parametrize(
    ("measured_fixed", "per_context"),
    [(2_308_710_404, 17612), (838_737_928, 17612)],  # what the 27B and a 9B read
)
def test_the_unprobed_bound_is_above_what_probes_read(measured_fixed, per_context):
    fixed, slope = unmeasured_workspace(CONFIG)
    assert fixed > measured_fixed and slope > per_context
    assert fixed == PREFILL_STEP * 2816 * 512


def _engine(tmp_path, monkeypatch, *, beside: bool):
    eng = Engine.__new__(Engine)
    (tmp_path / "config.json").write_text("{}")
    eng._model_path, eng._config, eng._load_beside_work = str(tmp_path), CONFIG, beside
    eng._kv_format, eng._estream_resident, eng._calibration_idle_s = "bf16", 0.0, 0.0
    probes = []
    monkeypatch.setattr(eng, "_memory_total_bytes", lambda: 64 << 30)
    monkeypatch.setattr(eng, "_key_plan", lambda: SimpleNamespace(split_invariant=True))
    monkeypatch.setattr(
        eng, "_probe_memory", lambda *a: probes.append(a) or ((65536, 0, 0), (1000, 2))
    )
    monkeypatch.setattr(eng, "_has_prefill_only", lambda measure: False)
    monkeypatch.setattr(
        eng,
        "_gate_from",
        lambda measured, workspace, measure: SimpleNamespace(
            **dict.fromkeys(
                ("kv_per_token", "expand_per_token", "retained_per_token", "workspace_bound",
                 "cache_fixed", "flush_per_token", "ckpt_per_token", "ckpt_fixed", "ckpt_spans",
                 "prefill_span"), 0
            ),
            workspace=workspace,
        ),
    )  # fmt: skip
    return eng, probes


def test_the_second_load_probes_nothing(tmp_path, monkeypatch):
    eng, probes = _engine(tmp_path, monkeypatch, beside=False)
    for _ in range(3):
        assert eng._build_memory_gate(packed_chunk=512).workspace == (1000, 2)
    assert len(probes) == 2  # measured twice, then remembered


def test_a_load_beside_replies_serves_on_the_bound_and_measures_when_idle(
    tmp_path, monkeypatch
):
    eng, probes = _engine(tmp_path, monkeypatch, beside=True)
    gate = eng._build_memory_gate(packed_chunk=512)
    assert probes == [] and gate.workspace == unmeasured_workspace(CONFIG)
    busy = [True, True, False]
    monkeypatch.setattr(eng, "_other_work", lambda: busy.pop(0) if busy else False)
    eng._batch_runner, eng._executor = SimpleNamespace(memory_gate=gate), None
    asyncio.run(eng._measure_when_idle())
    assert len(probes) == 2 and gate.workspace == (1000, 2)  # in place
    assert not gate.unmeasured
    assert eng._probe_pending is None


# --- H119 -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("work", [[0, 0], [-1, 5], [9 * 10**30, 1]])
def test_an_impossible_figure_is_not_used(tmp_path, work):
    key = probe_memo.name(str(tmp_path))
    for _ in range(2):
        gpu_probe.remember(
            key, {"cost": [1, 0, 0], "workspace": work, "fixed": 0, "seen": 2}
        )
    assert probe_memo.recall(key) is None


def test_a_probe_beside_a_read_is_not_kept(tmp_path, monkeypatch):
    from yunshu_engine import memory_ledger

    eng, probes = _engine(tmp_path, monkeypatch, beside=False)
    states = iter([(0, 0), (1, 0)] * 2)  # a read started while each probe ran
    monkeypatch.setattr(memory_ledger, "reads", lambda: next(states))
    for _ in range(2):
        eng._build_memory_gate(packed_chunk=512)
    assert probe_memo.recall(eng._probe_key(False, 512)) is None


def test_the_reading_thread_counts_its_reads():
    from yunshu_engine import memory_ledger

    started, _ = memory_ledger.reads()
    seen = []
    asyncio.run(
        memory_ledger.run_read(lambda handed: seen.append(memory_ledger.reads()))
    )
    assert seen == [(started + 1, 1)] and memory_ledger.reads() == (started + 1, 0)


def test_a_put_off_probe_gives_way_to_waiting_work(tmp_path, monkeypatch):
    eng, probes = _engine(tmp_path, monkeypatch, beside=True)
    gate = eng._build_memory_gate(packed_chunk=512)
    runner = SimpleNamespace(memory_gate=gate)
    eng._probe_and_apply(runner, lambda: True)  # a request is waiting: nothing runs
    assert probes == [] and eng._probe_pending is not None and gate.unmeasured
    spans = []

    def probe(measure, chunk, between):
        between()
        spans.append(1)
        between()  # the second span: the request arrived meanwhile
        return (65536, 0, 0), (1000, 2)

    monkeypatch.setattr(eng, "_probe_memory", probe)
    waiting = iter([False, False, True])
    eng._probe_and_apply(runner, lambda: next(waiting))
    assert spans == [1] and eng._probe_pending is not None


def test_a_model_with_prefill_only_slots_is_probed_at_load(tmp_path, monkeypatch):
    eng, probes = _engine(tmp_path, monkeypatch, beside=True)
    monkeypatch.setattr(eng, "_has_prefill_only", lambda measure: True)
    eng._build_memory_gate(measure=True)
    assert len(probes) == 1 and eng._probe_pending is None


@pytest.mark.parametrize("content", ["[1, 2]", '"x"', "null", "{broken"])
def test_a_certs_file_that_is_no_object_counts_as_empty(content):
    gpu_probe._cert_file().write_text(content)
    gpu_probe.remember("k", 1)
    assert gpu_probe.recall("k") == 1


def test_writers_beside_each_other_keep_every_entry():
    import threading

    threads = [
        threading.Thread(
            target=lambda i=i: [gpu_probe.remember(f"{i}.{n}", n) for n in range(30)]
        )
        for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(gpu_probe.recall(f"{i}.{n}") == n for i in range(4) for n in range(30))


def test_a_probe_that_cannot_measure_leaves_no_request_waiting_for_it(
    tmp_path, monkeypatch
):
    eng, probes = _engine(tmp_path, monkeypatch, beside=True)
    gate = eng._build_memory_gate(packed_chunk=512)
    monkeypatch.setattr(eng, "_probe_memory", lambda *a: (None, None))
    eng._probe_and_apply(SimpleNamespace(memory_gate=gate), lambda: False)
    assert eng._probe_pending is None and not gate.unmeasured
    assert gate.workspace == unmeasured_workspace(
        CONFIG
    )  # the generous bound stays (H130 F2)


# --- H130 -------------------------------------------------------------------------------------------------------


def _pending(tmp_path, monkeypatch):
    eng, probes = _engine(tmp_path, monkeypatch, beside=True)
    gate = eng._build_memory_gate(packed_chunk=512)
    gate.probe_wanted = threading.Event()
    return eng, gate, SimpleNamespace(memory_gate=gate)


@pytest.mark.parametrize("broken", ["_probe_memory", "_probe_key", "_gate_from"])
def test_a_probe_that_raises_leaves_no_request_waiting_for_it(
    tmp_path, monkeypatch, broken
):
    eng, gate, runner = _pending(tmp_path, monkeypatch)

    def fail(*a, **k):
        raise RuntimeError("no memory")

    monkeypatch.setattr(eng, broken, fail)
    with pytest.raises(RuntimeError):
        eng._probe_and_apply(runner, lambda: False)
    assert eng._probe_pending is None and not gate.unmeasured
    assert gate.workspace == unmeasured_workspace(CONFIG)  # the generous bound stays


def test_a_probe_that_cannot_measure_keeps_the_generous_bound(tmp_path, monkeypatch):
    eng, gate, runner = _pending(tmp_path, monkeypatch)
    monkeypatch.setattr(eng, "_probe_memory", lambda *a: (None, None))
    eng._probe_and_apply(runner, lambda: False)
    assert not gate.unmeasured and gate.workspace == unmeasured_workspace(CONFIG)


def test_a_first_pass_that_measured_is_used_when_the_second_did_not(
    tmp_path, monkeypatch
):
    eng, gate, runner = _pending(tmp_path, monkeypatch)
    results = iter([((65536, 0, 0), (1000, 2)), (None, None)])
    monkeypatch.setattr(eng, "_probe_memory", lambda *a: next(results))
    eng._probe_and_apply(runner, lambda: False)
    assert not gate.unmeasured and gate.workspace == (1000, 2) and gate.one_pass


def test_a_read_that_starts_between_the_passes_of_an_idle_probe_keeps_it_pending(
    tmp_path, monkeypatch
):
    from yunshu_engine import memory_ledger

    eng, gate, runner = _pending(tmp_path, monkeypatch)
    states = iter([(0, 0), (1, 0)])  # before the passes, after the first one
    monkeypatch.setattr(memory_ledger, "reads", lambda: next(states))
    eng._probe_and_apply(runner, lambda: False)
    assert eng._probe_pending is not None and gate.unmeasured
    assert probe_memo.recall(eng._probe_key(False, 512)) is None


def test_no_probe_starts_beside_a_read(tmp_path, monkeypatch):
    from yunshu_engine import memory_ledger

    eng, gate, runner = _pending(tmp_path, monkeypatch)
    monkeypatch.setattr(memory_ledger, "reads", lambda: (1, 1))
    monkeypatch.setattr(
        eng, "_probe_memory", lambda *a: pytest.fail("probed beside a read")
    )
    eng._probe_and_apply(runner, lambda: False)
    assert eng._probe_pending is not None


def test_a_refused_request_gets_the_probe_at_once_and_one_pass_only(
    tmp_path, monkeypatch
):
    eng, gate, runner = _pending(tmp_path, monkeypatch)
    eng._batch_runner, eng._executor = runner, None
    eng._calibration_idle_s = 3600.0  # without "asked" heard this would wait an hour
    monkeypatch.setattr(eng, "_other_work", lambda: True)
    gate.probe_wanted.set()
    passes = []

    def probe(measure, chunk, between):
        between()
        passes.append(gate.probe_wanted.is_set())
        return (65536, 0, 0), (1000, 2)

    monkeypatch.setattr(eng, "_probe_memory", probe)

    async def run():
        task = asyncio.ensure_future(eng._measure_when_idle())
        for _ in range(200):
            await asyncio.sleep(0.01)
            if passes and not gate.probe_wanted.is_set():
                break
        task.cancel()

    asyncio.run(run())
    assert passes == [True]  # the second pass gave way to the other work
    assert eng._probe_pending is not None


def test_giving_way_is_not_an_ordinary_exception():
    from yunshu_engine.engine import _GaveWay

    assert not issubclass(_GaveWay, Exception)


def test_the_packed_probe_asks_between_its_spans(monkeypatch):
    from yunshu_engine.round_driver import probe

    asked = []

    class Stop(BaseException):
        pass

    def between():
        asked.append(1)
        if len(asked) == 2:
            raise Stop

    layer = SimpleNamespace(lm=None, new_cache=lambda: [])
    monkeypatch.setattr(probe, "_probe_vocab", lambda lm: 8)
    monkeypatch.setattr(probe, "_segment", lambda *a: SimpleNamespace(length=8))
    monkeypatch.setattr(probe, "_span", lambda layer, seg, at: None)
    monkeypatch.setattr(probe, "_bytes", lambda cache: 0)
    with pytest.raises(Stop):
        probe.measure_prefill_workspace(layer, 8, 512, 8, step=8, between=between)
    assert len(asked) == 2


# --- H130 G1, G2 ------------------------------------------------------------------------------------------------


def test_a_server_that_is_never_quiet_is_refused_once_and_then_judged(
    tmp_path, monkeypatch
):
    eng, gate, runner = _pending(tmp_path, monkeypatch)
    monkeypatch.setattr(eng, "_other_work", lambda: True)
    passes = []

    def probe(measure, chunk, between):
        between()
        passes.append(1)
        return (65536, 0, 0), (1000, 2)

    monkeypatch.setattr(eng, "_probe_memory", probe)
    for _ in range(8):  # a refused request each time the gate is still on the bound
        if gate.unmeasured:
            gate.probe_wanted.set()
            eng._probe_and_apply(runner, lambda: not gate.probe_wanted.is_set())
    assert len(passes) == 1 and not gate.unmeasured
    assert (
        gate.workspace == (1000, 2) and gate.one_pass
    )  # one pass: the total carries a margin (H131)
    assert eng._probe_pending is not None  # the second pass still to come


def test_a_read_that_lasts_is_no_spin_on_the_mlx_thread(tmp_path, monkeypatch):
    from yunshu_engine import memory_ledger, spec_calibrate

    eng, gate, runner = _pending(tmp_path, monkeypatch)
    eng._batch_runner, eng._executor = runner, None
    monkeypatch.setattr(eng, "_other_work", lambda: False)
    monkeypatch.setattr(spec_calibrate, "TICK_S", 0.05)
    monkeypatch.setattr(memory_ledger, "reads", lambda: (1, 1))
    gate.probe_wanted.set()
    tries = []
    real = eng._probe_and_apply
    monkeypatch.setattr(eng, "_probe_and_apply", lambda *a: (tries.append(1), real(*a)))

    async def run():
        task = asyncio.ensure_future(eng._measure_when_idle())
        await asyncio.sleep(0.5)
        task.cancel()

    asyncio.run(run())
    assert 1 <= len(tries) <= 0.5 / 0.05 + 2


def test_one_pass_raises_the_total_by_the_share_of_the_context():
    from yunshu_engine.memory_admission import MemoryGate, one_pass_share

    assert one_pass_share(2000) == one_pass_share(32768) == 1.15
    assert one_pass_share(65536) == 1.5 and 1.15 < one_pass_share(60000) < 1.5
    assert one_pass_share(200000) == 2.0
    gate = MemoryGate.__new__(MemoryGate)
    gate.workspace, gate.workspace_bound, gate.one_pass = (1 << 30, 1000), None, False
    plain = gate.chunk_workspace(2048, 2000)
    gate.one_pass = True
    assert gate.chunk_workspace(2048, 2000) == int(plain * 1.15)


def _wait(gate, job):
    from yunshu_engine import batch_runner as br

    runner = br.BatchRunner.__new__(br.BatchRunner)
    runner.memory_gate = gate
    return runner, job


def test_a_held_request_asks_for_the_next_pass(tmp_path, monkeypatch):
    """H131: a request the gate does not admit on an unfinished measurement sets "asked"."""
    from yunshu_engine import batch_runner as br

    for unfinished in ("unmeasured", "one_pass"):
        gate = SimpleNamespace(
            unmeasured=unfinished == "unmeasured",
            one_pass=unfinished == "one_pass",
            probe_wanted=threading.Event(),
            holds=0,
            rev=0,
            hard_free=lambda: None,
            estimate=lambda *a: 100,
            needs_held_release=lambda n: False,
            kv_per_token=1,
        )
        held = SimpleNamespace(
            admit=False,
            refuse=False,
            detail="little headroom",
            reason="memory",
            busy=False,
        )
        runner = br.BatchRunner.__new__(br.BatchRunner)
        runner.memory_gate = gate
        runner.ledger = SimpleNamespace(
            would_refuse=lambda *a, **k: False,
            want_idle_models=lambda *a, **k: None,
            go_for=lambda *a, **k: None,
        )
        monkeypatch.setattr(br.BatchRunner, "_judge_job", lambda *a: held)
        monkeypatch.setattr(br.BatchRunner, "_bill_adoption", lambda self, job: None)
        monkeypatch.setattr(
            br.BatchRunner, "_ticket_held_bytes", staticmethod(lambda job, gate: 0)
        )
        monkeypatch.setattr(br.BatchRunner, "_decode_follows", lambda self, job: False)
        job = SimpleNamespace(
            ids=[1] * 4,
            max_tokens=4,
            mem_est=0,
            mem_held_at=0.0,
            adopt_saved=0,
            adopted_tokens=0,
            priority=0,
            terminal=False,
            reference_only=False,
            flush_off=False,
            stats=SimpleNamespace(queue_reason=None, queue_detail=None, extra={}),
        )
        assert runner._memory_wait(job, []) is True
        assert gate.probe_wanted.is_set(), unfinished
        gate.rev, gate.estimate = 1, lambda *a: 200  # measured meanwhile
        assert runner._memory_wait(job, []) is True and job.mem_est == 200


# --- H131 J1-J3 --------------------------------------------------------------------------------------------------


def _memory_runner(monkeypatch, gate, admit_up_to):
    from yunshu_engine import batch_runner as br

    runner = br.BatchRunner.__new__(br.BatchRunner)
    runner.memory_gate = gate
    runner.ledger = SimpleNamespace(
        would_refuse=lambda *a, **k: False, want_idle_models=lambda *a, **k: None,
        go_for=lambda *a, **k: None, RETRY_AFTER_S=5,
    )  # fmt: skip

    def judge(self, job, g, own, running):
        ok = job.mem_est <= admit_up_to
        return SimpleNamespace(
            admit=ok, refuse=not ok, detail="d", busy=False, reason="memory",
            limit_bytes=admit_up_to, short_bytes=0,
        )  # fmt: skip

    monkeypatch.setattr(br.BatchRunner, "_judge_job", judge)
    monkeypatch.setattr(br.BatchRunner, "_bill_adoption", lambda self, job: None)
    monkeypatch.setattr(
        br.BatchRunner, "_ticket_held_bytes", staticmethod(lambda job, gate: 0)
    )
    monkeypatch.setattr(br.BatchRunner, "_decode_follows", lambda self, job: False)
    monkeypatch.setattr(br.BatchRunner, "_promised_bytes", lambda self, running, job: 0)
    monkeypatch.setattr(br.BatchRunner, "_any_active", lambda self, running, job: False)
    monkeypatch.setattr(br.BatchRunner, "_other_bytes", lambda self: 0)
    job = br._Job.__new__(br._Job)
    job.ids, job.max_tokens, job.mem_est, job.mem_held_at = [1] * 34900, 4, 0, 0.0
    job.adopt_saved, job.adopted_tokens, job.priority, job.mem_rev = 0, 0, 0, 0
    job.reference_only, job.flush_off, job.cache_store, job.load = (
        False,
        False,
        False,
        None,
    )
    job.stats = SimpleNamespace(queue_reason=None, queue_detail=None, extra={})
    return runner, job


def _gate(estimate, **kw):
    return SimpleNamespace(
        estimate=lambda *a: int(estimate() * (1 << 30)), probe_wanted=threading.Event(), holds=0,
        flush_bytes=lambda n: 1 << 30, flush_per_token=0, kv_per_token=0, hard_free=lambda: None,
        needs_held_release=lambda n: False, **kw,
    )  # fmt: skip


def test_a_prompt_stopped_only_by_the_margin_of_one_pass_hears_later(monkeypatch):
    """J1: 27B, 34,900 tokens, 10 GiB free: 11.43 GiB with the margin of one pass, 8.69 once measured twice."""
    from yunshu_engine.memory_admission import MemoryBusyError

    state = {"need": 11.43}
    gate = _gate(
        lambda: state["need"], unmeasured=False, one_pass=True, second_due=True, rev=0
    )
    runner, job = _memory_runner(monkeypatch, gate, 10 * (1 << 30))
    with pytest.raises(MemoryBusyError):
        runner._memory_wait(job, [])
    assert gate.probe_wanted.is_set()
    state["need"], gate.rev, gate.one_pass, gate.second_due = 8.69, 1, False, False
    assert runner._memory_wait(job, []) is False  # admitted after the second round


def test_a_later_estimate_keeps_what_was_taken_off(monkeypatch):
    """J2: a reference checkpoint (or a skipped store) makes no flush copy, the first time and after a measurement."""
    gate = _gate(
        lambda: 17.68, unmeasured=False, one_pass=False, second_due=False, rev=0
    )
    runner, job = _memory_runner(monkeypatch, gate, 100 * (1 << 30))
    job.flush_off = True
    runner._memory_wait(job, [])
    first = job.mem_est
    gate.rev = 1
    runner._memory_wait(job, [])
    assert job.mem_est == first == int(17.68 * (1 << 30)) - (1 << 30)


@pytest.mark.parametrize("room, deep", [(None, True), (1 << 45, True), (1 << 30, None)])
def test_the_probe_looks_at_the_room_first(tmp_path, monkeypatch, room, deep):
    """J3: the deep probe when it fits, else nothing now (a request hears "later")."""
    eng, gate, runner = _pending(tmp_path, monkeypatch)
    gate.available = lambda: room
    seen = []

    def probe(measure, chunk, between, deep=True):
        seen.append(deep)
        return (65536, 0, 0), (1000, 2)

    monkeypatch.setattr(eng, "_probe_memory", probe)
    monkeypatch.setattr(eng, "_other_work", lambda: True)
    eng._probe_and_apply(runner, lambda: False)
    if deep is None:
        assert not seen and eng._probe_pending is not None and gate.unmeasured
        # a Mac that never has the room: once nothing else runs the short probe goes ahead, so "later" ends
        monkeypatch.setattr(eng, "_other_work", lambda: False)
        eng._probe_and_apply(runner, lambda: False)
        assert seen[0] is False and not gate.unmeasured
    else:
        assert seen[0] is True


def test_a_probe_that_only_fits_short_runs_short_and_books_its_memory(
    tmp_path, monkeypatch
):
    from yunshu_engine import memory_ledger
    from yunshu_engine.memory_admission import PREFILL_STEP, unmeasured_workspace

    eng, gate, runner = _pending(tmp_path, monkeypatch)
    fixed, per = unmeasured_workspace(CONFIG)
    gate.available = lambda: fixed + (per + 2000) * 3 * PREFILL_STEP * 2
    booked = []

    def probe(measure, chunk, between, deep=True):
        booked.append(
            (
                deep,
                sum(
                    x.nbytes
                    for x in memory_ledger.get_ledger()._leases
                    if x.owner == "probe:memory"
                ),
            )
        )
        return (65536, 0, 0), (1000, 2)

    monkeypatch.setattr(eng, "_probe_memory", probe)
    eng._probe_and_apply(runner, lambda: False)
    assert booked and booked[0][0] is False and booked[0][1] > 0
    assert not [
        x for x in memory_ledger.get_ledger()._leases if x.owner == "probe:memory"
    ]
