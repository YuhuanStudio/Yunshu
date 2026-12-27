"""The capture hooks of the quality gate (scripts/kldcap/qhooks.py): record variants, request matching, prefill records from an offset."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from kldcap import qhooks  # noqa: E402


def _logits(seed=0, rows=4, vocab=300):
    return mx.array(
        np.random.default_rng(seed).normal(size=(rows, vocab)) * 3, mx.float32
    )


def test_identity_variant_is_the_top_k_and_the_logprob_of_the_next_token():
    lg = _logits()
    nxt = mx.array([5, 6, 7, -1], dtype=mx.int32)
    ids, lp, ch = qhooks.topk_rows(lg, nxt, ("id",))["id"]
    ref = np.array(lg)
    order = np.argsort(-ref, axis=1, kind="stable")[:, : qhooks.K]
    assert (ids == order).all()
    lse = np.log(np.exp(ref - ref.max(1, keepdims=True)).sum(1)) + ref.max(1)
    assert np.allclose(
        ch[:3], ref[[0, 1, 2], [5, 6, 7]] - lse[:3], atol=1e-5
    ) and np.isnan(ch[3])
    assert np.allclose(lp, np.take_along_axis(ref, order, 1) - lse[:, None], atol=1e-5)


def test_scale_variant_moves_the_distribution_and_ties_variant_only_the_order_of_equal_logits():
    lg = np.array(_logits(rows=2))
    lg[0, 10] = lg[0, 20] = lg[0].max() + 1.0  # an exact top-2 tie
    x = mx.array(lg)
    nxt = mx.array([1, 1], dtype=mx.int32)
    out = qhooks.topk_rows(x, nxt, ("id", "scale0985", "tiesrev", "tiesgrid"))
    assert not np.allclose(out["id"][1], out["scale0985"][1])
    assert (
        out["id"][0][0, 0] == 10 and out["tiesrev"][0][0, 0] == 20
    )  # lower id first, and reversed
    assert np.allclose(out["id"][1], out["tiesrev"][1])  # the probabilities do not move
    assert out["tiesgrid"][0].shape == out["id"][0].shape and not np.allclose(
        out["id"][1], out["tiesgrid"][1]
    )


def _plan(tmp_path, reqs, group="plain"):
    (tmp_path / "_plan.json").write_text(json.dumps(dict(group=group, reqs=reqs)))
    return qhooks.Plan(tmp_path / "_plan.json")


def test_a_request_is_matched_by_the_tail_of_its_prompt(tmp_path):
    ids = list(range(100, 140))
    plan = _plan(
        tmp_path,
        [
            dict(
                wid="w",
                tail=ids[-qhooks.TAIL :],
                prompt_len=40,
                forced=[1],
                record_prefill=True,
            )
        ],
    )
    assert plan.match(ids)["wid"] == "w"
    assert plan.match([7, *ids])["wid"] == "w"  # the engine may add a token in front
    assert plan.match(list(range(40))) is None
    assert plan.recording()["wid"] == "w" and plan.group() == "plain"


def test_prefill_segments_are_recorded_from_the_restored_offset_and_written_when_the_prompt_ends(
    tmp_path,
):
    ids = list(range(10, 210))
    req = dict(
        wid="w",
        ids=ids,
        prompt_len=200,
        tail=ids[-qhooks.TAIL :],
        forced=[77],
        record_prefill=True,
    )
    rec = qhooks.Recorder(tmp_path, ("id",))
    rec.plan = _plan(tmp_path, [req])
    vocab = 300
    head = lambda h: (
        mx.zeros((1, h.shape[1], vocab)) + mx.arange(vocab)[None, None, :] * 0.01
    )  # noqa: E731
    hidden = mx.zeros((1, 72, 4))
    rec.prefill_segment(ids[64:136], 64, hidden, head)  # a restore starts at 64
    assert not list((tmp_path / "id").glob("*/*.npz"))
    rec.prefill_segment(ids[136:200], 136, mx.zeros((1, 64, 4)), head)
    z = np.load(tmp_path / "id" / "prefill" / "w.npz")
    assert z["pos"][0] == 64 and z["pos"][-1] == 199 and len(z["pos"]) == 136
    assert z["tokens"].tolist() == ids[64:200]
    assert (
        z["next_lp"][0] != 0 and not np.isnan(z["next_lp"]).any()
    )  # the last position's next token is forced[0]
    assert json.loads((tmp_path / "_engage.json").read_text())["restored"]["w"] == 64


def test_a_segment_of_another_request_is_not_recorded(tmp_path):
    ids = list(range(10, 60))
    rec = qhooks.Recorder(tmp_path, ("id",))
    rec.plan = _plan(
        tmp_path,
        [
            dict(
                wid="w",
                ids=ids,
                prompt_len=50,
                tail=ids,
                forced=[],
                record_prefill=True,
            )
        ],
    )
    rec.prefill_segment(
        [1, 2, 3], 0, mx.zeros((1, 3, 4)), lambda h: mx.zeros((1, 3, 9))
    )
    assert (
        not rec.pre
        and json.loads((tmp_path / "_engage.json").read_text())[
            "prefill_foreign_segments"
        ]
        == 1
    )


def test_round_mantissa_keeps_dtype_and_bounds_the_relative_error():
    x = mx.array(np.random.default_rng(0).normal(size=(64,)) + 3, mx.bfloat16)
    y = qhooks.round_mantissa(x, 3)
    xf, yf = np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32))
    rel = np.abs(yf - xf) / np.abs(xf)
    assert y.dtype == mx.bfloat16 and rel.max() <= 2.0**-3 + 1e-3 and rel.max() > 0


def test_an_ulp_flip_changes_a_few_entries_by_one_unit_in_the_last_place():
    x = mx.array(np.random.default_rng(0).normal(size=(4096,)) + 3, mx.bfloat16)
    y = qhooks.flip_ulps(x, 1)
    a, b = (np.array(v.view(mx.uint16)).astype(int) for v in (x, y))
    moved = a != b
    assert y.dtype == x.dtype and np.abs(a - b).max() == 1
    assert 0.5 / 64 < moved.mean() < 2 / 64
    assert (np.array(qhooks.flip_ulps(x, 1).view(mx.uint16)) == b).all()
    assert (np.array(qhooks.flip_ulps(x, 2).view(mx.uint16)) != b).any()


def test_the_teacher_is_float32_everywhere_and_scores_like_one_forward(monkeypatch):
    """Every parameter and layer output is float32; a prompt in two spans and the nudged input are runs of the same window."""
    pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    monkeypatch.setenv(
        "MLX_ENABLE_TF32", "0"
    )  # its import sets it: given back after the test
    from kldcap import teacher

    from tests.support.round_driver_flashnext_support import make_tiny

    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        lm, _ = make_tiny()
        cls = type(lm.model.layers[0])
        monkeypatch.setattr(cls, "__call__", cls.__call__)  # put back afterwards
        lm.set_dtype(mx.bfloat16)  # as a served checkpoint
        t = object.__new__(teacher.Teacher)
        t.lm, t.layers, t.attention = lm, set(), [1]
        teacher.widen(lm)
        from mlx.utils import tree_flatten

        assert not {str(a.dtype) for _, a in tree_flatten(lm.parameters())} & {
            "mlx.core.bfloat16",
            "mlx.core.float16",
        }
        teacher.watch_layers(lm, t.layers)
        ids = [1 + (5 * i) % 60 for i in range(150)]
        whole = t.record(ids)
        assert whole["pos"].tolist() == list(range(150))
        assert whole["next_lp"][:-1].max() <= 0 and np.isnan(whole["next_lp"][-1])
        last = t.record(ids, at=[149], cuts=(teacher.cut_of(150),))
        assert teacher.cut_of(150) == 128 and last["pos"].tolist() == [149]
        np.testing.assert_allclose(last["lp"][0], whole["lp"][149], atol=1e-2)
        nudged = t.record(ids, at=[70, 149], nudge=True)
        assert nudged["pos"].tolist() == [70, 149]
        t.check()
        t.layers.add("mlx.core.bfloat16")
        with pytest.raises(RuntimeError, match="not exact float32"):
            t.check()
    finally:
        mx.set_default_device(before)


def test_evictions_are_counted_on_the_table_the_cache_manager_uses(
    tmp_path, monkeypatch
):
    """1223-140225: the hook wrapped a class nothing uses, and a server that evicted read 0."""
    from types import SimpleNamespace

    from yunshu_engine import apc_manager, cache_observation

    monkeypatch.setattr(cache_observation.ObservedCache, "popitem", cache_observation.ObservedCache.popitem)  # fmt: skip
    rec = qhooks.Recorder(tmp_path, ("id",))
    qhooks.install_eviction_count(rec)
    manager = apc_manager.YunshuAPCManager(num_blocks=8, block_size=16)
    seen = SimpleNamespace(event=lambda *a: None, reason="lru")
    table = manager._exact_cache  # the real one
    table.observation, table.spill, table.protect = seen, None, None
    table["a"] = table["b"] = SimpleNamespace(token_ids=(1, 2))
    table.popitem(last=False)
    assert rec.engage["ram_evictions"] == 1


def test_every_refusal_of_a_takeover_is_counted_with_its_reason(monkeypatch):
    """12-27, SPEC-148 step 1: the handover cell measured 4 requests and 2 declines and could not say which request was which,
    because only one of the engine's three silent refusals was counted."""
    import threading
    from types import SimpleNamespace

    from kldcap import qhand

    from yunshu_engine import apc_manager, engagement

    got: list[str] = []
    took: list[object] = [None]
    monkeypatch.setattr(engagement, "count", lambda name, n=1: got.append(name))
    monkeypatch.setattr(apc_manager, "_kv_cells", lambda cells: list(cells))
    monkeypatch.setattr(
        apc_manager.YunshuAPCManager,
        "_try_adopt_exact_entry",
        lambda self, *a: took[0],
    )  # fmt: skip
    qhooks.install_adoption_count()
    adopt = apc_manager.YunshuAPCManager._try_adopt_exact_entry

    def background(value):
        monkeypatch.setattr(
            apc_manager, "_BACKGROUND", SimpleNamespace(get=lambda: value)
        )  # fmt: skip

    # the checkpoint holds 3 tokens in buffers of 4; the next turn asks for 5
    def mgr(room=4, fresh=False, held=True):
        cells = (
            {
                "k0": SimpleNamespace(
                    token_ids=(1, 2, 3),
                    extra_hash=0,
                    prompt_cache=[
                        SimpleNamespace(keys=SimpleNamespace(shape=(1, 1, room)))
                    ],
                )
            }
            if held
            else {}
        )  # fmt: skip
        return SimpleNamespace(
            lock=threading.Lock(),
            _exact_cache=cells,
            _extra_of=lambda *a, **k: 0,
            _is_fresh_tip=lambda key: fresh,
        )

    tokens = (1, 2, 3, 4, 5)
    background(False)
    got.clear()
    adopt(mgr(), tokens, {}, {}, 3)
    assert got == [qhand.ATTEMPTED, qhand.TOO_SMALL]
    got.clear()
    adopt(
        mgr(room=8), tokens, {}, {}, 3
    )  # it had the room and still took nothing: not this hook's reason
    assert got == [qhand.ATTEMPTED]
    got.clear()
    adopt(mgr(held=False), tokens, {}, {}, 3)
    assert got == [qhand.ATTEMPTED, qhand.NO_ENTRY]
    background(True)
    got.clear()
    adopt(mgr(room=8, fresh=True), tokens, {}, {}, 3)
    assert got == [qhand.ATTEMPTED, qhand.FRESH_TIP]
    got.clear()
    adopt(
        mgr(room=8), tokens, {}, {}, 3
    )  # a fresh tip only when the row is in the background
    assert got == [qhand.ATTEMPTED]
    got.clear()
    adopt(mgr(), tokens, {}, {}, 0)  # no boundary locked: the engine never looked
    assert got == []
    background(False)
    took[0] = (None, "k0")
    got.clear()
    adopt(mgr(), tokens, {}, {}, 3)
    assert got == []  # it took one over: nothing to explain
    took[0] = None
    # a hook is advisory: a refusal it cannot read leaves the cell to fail, and never brings the server down
    monkeypatch.setattr(
        apc_manager, "_kv_cells", lambda cells: (_ for _ in ()).throw(ValueError())
    )  # fmt: skip
    got.clear()
    assert adopt(mgr(), tokens, {}, {}, 3) is None
    assert got == [qhand.ATTEMPTED]


def test_rows_dropped_in_the_middle_are_counted_by_where_they_were(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from yunshu_engine.round_driver import driver as rd

    monkeypatch.setattr(rd.RoundDriver, "remove", lambda self, handle, **kw: None)
    rec = qhooks.Recorder(tmp_path, ("id",))
    qhooks.install_removal_count(rec)

    def row(handle, generated, finished=False):
        return SimpleNamespace(req=SimpleNamespace(handle=handle), generated=generated, finished=finished)  # fmt: skip

    handles = [object() for _ in range(4)]
    driver = SimpleNamespace(rows=[row(handles[0], 0), row(handles[1], 5), row(handles[2], 9, True)])  # fmt: skip
    for h in handles:  # the last never got a row
        rd.RoundDriver.remove(driver, h)
    assert rec.engage == {"removed_in_prompt": 1, "removed_in_reply": 1}


def test_a_write_of_the_handover_cell_starts_late_and_no_other_does(
    tmp_path, monkeypatch
):
    import threading

    from kldcap import qhand

    from yunshu_engine.apc_manager import SpillDiskStore

    done = []
    monkeypatch.setattr(SpillDiskStore, "_write_payload", lambda self, *a: done.append(a))  # fmt: skip
    monkeypatch.setattr(qhand, "SLOW_WRITE", 0.01)
    rec = qhooks.Recorder(tmp_path, ("id",))
    qhooks.install_slow_writes(rec)
    store = object.__new__(SpillDiskStore)

    def write(group, name):
        (tmp_path / "_plan.json").write_text(json.dumps(dict(group=group, reqs=[])) + " " * len(done))  # fmt: skip
        t = threading.Thread(target=store._write_payload, args=(group,), name=name)
        t.start()
        t.join()

    write("handserve", "apc-disk-0")
    assert rec.engage["slow_writes"] == 1
    write("apc", "apc-disk-0")
    write("handserve", "other")
    assert rec.engage["slow_writes"] == 1 and len(done) == 3


def test_the_two_neutral_arms_change_the_cut_and_the_kernel_and_nothing_else(tmp_path, monkeypatch):  # fmt: skip
    from types import SimpleNamespace

    from yunshu_engine.arch.qwen4.kernels import hc_prefill
    from yunshu_engine.round_driver import driver as rd

    rec = qhooks.Recorder(tmp_path, ("id",))
    monkeypatch.setattr(hc_prefill, "install", lambda: True)
    qhooks.apply_mode("n-hc-stock", rec)
    assert hc_prefill.install() is False  # upstream's loop stays

    seen = []
    monkeypatch.setattr(rd.RoundDriver, "_prefill_step", lambda self: seen.append(self.chunk))  # fmt: skip
    qhooks.install_chunk(rec)
    driver = SimpleNamespace(chunk=2048, idle_budget=2048)
    step = rd.RoundDriver._prefill_step

    def plan(chunk):
        req = dict(wid="w", record_prefill=True, tail=[], ids=[], prompt_len=0, chunk=chunk)  # fmt: skip
        (tmp_path / "_plan.json").write_text(json.dumps(dict(group="plain", reqs=[req])) + " " * len(seen))  # fmt: skip

    plan(None)
    step(driver)
    qhooks.apply_mode("n-chunk=1024", rec)
    step(driver)
    plan(512)  # the path that has a width of its own keeps it
    step(driver)
    assert seen == [2048, 1024, 512]


def test_each_part_of_a_server_keeps_its_own_switches(tmp_path, monkeypatch):
    """12-26: server J is started twice with other settings on purpose; the second start was refused by the record of the first."""
    from types import SimpleNamespace as N

    from yunshu_engine.round_driver import driver as rd

    def serve(part, value):
        monkeypatch.setenv("QG_PART", part)
        monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", value)
        monkeypatch.setenv("MLX_SOME_TOKEN", "hidden")
        # through the hook of the driver: a seed is no recorded request (12-27: its part had no record, and every SSD capture would have been refused)
        monkeypatch.setattr(rd.RoundDriver, "_logits", lambda self, h: h)
        monkeypatch.setattr(rd.RoundDriver, "_draw", lambda self, items, h, t, **k: [(items[0], None, None)])  # fmt: skip
        # the hooks of a capture server stay for its whole life: these two go back with the others when the test ends
        for name in ("_forced_window", "_pipeline_ok"):
            monkeypatch.setattr(rd.RoundDriver, name, getattr(rd.RoundDriver, name))
        rec = qhooks.Recorder(tmp_path, ("id",))
        rec.plan = _plan(tmp_path, [], group="apcssd")
        qhooks.install_decode(rec)
        prompt = N(kind="p", end=1, row=N(req=N(ids=[1])))
        rd.RoundDriver._draw(None, [prompt], None, mx.zeros((1, 4)))

    serve("0", "0.1")
    serve("1", "8")
    kept = [json.loads((tmp_path / f).read_text()) for f in ("_env.json", "_env.1.json")]  # fmt: skip
    assert [k["YUNSHU_APC_MEMORY_GB"] for k in kept] == ["0.1", "8"]
    assert all(k["MLX_SOME_TOKEN"]["set"] is True for k in kept)
    assert all(set(k["MLX_SOME_TOKEN"]) == {"set", "hmac_sha256"} for k in kept)
    (tmp_path / "_env.1.json").write_text(json.dumps(kept[1] | {"gpuq_device": "m5"}))
    serve("0", "0.1")  # another shard of the same part
    serve("1", "8")
    with pytest.raises(RuntimeError, match=r"part 1 .*YUNSHU_APC_MEMORY_GB=4 \(8\)"):
        serve("1", "4")


def test_a_failed_request_brings_the_last_lines_of_the_server(tmp_path, monkeypatch):
    from types import SimpleNamespace as N

    from kldcap import qrun

    def refuse(*a):
        raise RuntimeError("/v1/completions 500")

    monkeypatch.setattr(qrun, "ask", refuse)
    monkeypatch.setattr(qrun, "outputs", lambda *a: [])
    monkeypatch.setattr(qrun.qbusy, "given_up", lambda g: None)
    group = N(name="plain", concurrent=False, doc=dict, reqs=[N(wid="w", text="", max_tokens=1)])  # fmt: skip
    srv = N(url="", model_id="", tail=lambda: "EngineStreamError: other switches")
    with pytest.raises(
        RuntimeError, match="(?s)w: /v1/completions 500.*other switches"
    ):
        qrun.run_group(srv, tmp_path, group, ["id"], [])


def test_a_checkpoint_without_room_for_the_prompt_is_counted(monkeypatch):
    """The engine declines it without a trace; one that is not there, or that is taken over, is not counted."""
    from types import SimpleNamespace as N

    from kldcap import qhand

    from yunshu_engine import apc_manager, engagement

    cls = apc_manager.YunshuAPCManager
    monkeypatch.setattr(cls, "_try_adopt_exact_entry", cls._try_adopt_exact_entry)
    qhooks.install_adoption_count()
    manager = cls(num_blocks=8, block_size=16)
    count = lambda: engagement.snapshot().get(qhand.TOO_SMALL, {}).get("count", 0)  # noqa: E731

    def ask(length, room, prompt):
        kv = mx.zeros((1, 1, room, 4))
        entry = N(token_ids=tuple(range(length)), extra_hash=manager._extra_of((), {}), prompt_cache=[N(keys=kv, values=kv)])  # fmt: skip
        manager._exact_cache.clear()
        manager._exact_cache["k"] = entry
        before = count()
        manager._try_adopt_exact_entry(list(range(prompt)), (), {}, 64)
        return count() - before

    assert ask(64, 64, 100) == 1
    assert ask(48, 48, 100) == 0  # no checkpoint of that length
    assert ask(64, 128, 100) == 0  # room enough: whatever stops it, it is not the room


def test_a_client_leaves_in_the_reply_and_not_at_a_keep_alive(monkeypatch):
    """1226-224550: a prompt of more than 5 s brings a second keep-alive, which counted as the reply: 4 rows were dropped in one and 128 in a prompt."""
    from types import SimpleNamespace as N

    from kldcap import qrun

    def client(*events):
        left: list = []
        stream = iter([line for e in events for line in (e + "\n", "\n")])

        class Reply:
            status = 200

            def __iter__(self):
                return (x.encode() for x in stream)

        con = N(request=lambda *a: None, getresponse=Reply, close=lambda: left.extend(stream))  # fmt: skip
        monkeypatch.setattr(qrun.http.client, "HTTPConnection", lambda *a, **k: con)
        return qrun.give_up("http://h:1", "m", "text", "tokens"), left

    empty, word = (
        "data: " + json.dumps(dict(choices=[dict(text=t)])) for t in ("", "a")
    )
    open_, left = client(": keep-alive", ": keep-alive", empty, word, word, "data: [DONE]")  # fmt: skip
    assert open_ and left[1:] == [word + "\n", "\n", "data: [DONE]\n", "\n"]
    assert client(": keep-alive", empty, "data: [DONE]") == (False, [])


def test_effective_settings_follow_each_server_home_without_refusing_a_resume(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("YUNSHU_HOME", raising=False)
    monkeypatch.delenv("YUNSHU_TTS_CACHE_DIR", raising=False)
    for home in (tmp_path / "home-a", tmp_path / "home-b"):
        monkeypatch.setenv("HOME", str(home))
        qhooks.Recorder(tmp_path, ("id",)).note_switches()
    got = json.loads((tmp_path / "_settings.json").read_text())
    assert str(tmp_path / "home-b") in got["YUNSHU_TTS_CACHE_DIR"]
