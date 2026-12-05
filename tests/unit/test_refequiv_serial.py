"""refequiv keeps at most one worker resident for a model whose two copies do not fit the job (11-23: Flash-Next, 190 GB host swap, job stopped)."""

from tests.support.refequiv_runner_support import FakeWorker
from yunshu_verify.refequiv import runner


class Live:
    """Counts the workers alive at once: spawn() opens one, quit() closes it."""

    def __init__(self):
        self.alive, self.peak, self.spawned = 0, 0, []

    def spawn(self, tree, model, mode, ctx, log, **kw):
        w = FakeWorker(tree, model, mode, ctx, log)
        w.ready["peak_gb"] = 100.0
        self.alive += 1
        self.peak = max(self.peak, self.alive)
        self.spawned.append(tree)
        orig = w.quit

        def quit_():
            if not w.quit_called:
                self.alive -= 1
            orig()

        w.quit = quit_
        return w


def test_the_default_keeps_base_and_candidate_resident_together(tmp_path):
    live = Live()
    runner.measure("b", "c", "m", "mtp", reps=12, outdir=tmp_path, spawn=live.spawn)
    assert live.peak == 2


def test_a_serial_run_never_has_two_workers_resident(tmp_path):
    live = Live()
    r = runner.measure(
        "b", "c", "m", "mtp", reps=12, outdir=tmp_path, spawn=live.spawn, serial=True
    )
    assert live.peak == 1 and live.spawned == ["b", "c", "b"]
    assert r["serial"] is True and r["peak_gb"] == {
        "base": 100.0,
        "cand": 100.0,
        "base2": 100.0,
    }


def test_serial_is_chosen_when_two_copies_exceed_the_resident_budget():
    assert runner.serial_needed(115.0) and not runner.serial_needed(46.0)


def test_a_streamed_model_is_sized_by_its_pinned_plan_and_runs_serial():
    """11-24: refequiv on GLM-5.3 was OOM-killed (the automatic streaming plan took 107 GiB, job peak 224 GB, 97 GB swap): the catalog row pins a
    resident share and a reservation, the same env goes to both trees, and the reservation is above the resident-pair budget so the run is serial."""
    from yunshu_verify.session import catalog_entry

    mem, env = runner.streamed_footprint(catalog_entry("glm-5.3"))
    assert env == {"YUNSHU_ESTREAM_RESIDENT": "0.3"} and mem == 57.0
    assert mem < catalog_entry("glm-5.3")["mem_gb"] and runner.serial_needed(mem)
    # a model with no pinned plan keeps its catalog reservation and gets no env
    assert runner.streamed_footprint({"mem_gb": 46}) == (46.0, {})


def _line(name, barrier=1, binds=5, grid="2048,1,1"):
    return f"{name}\t{grid}\t32,1,1\tT\t{barrier}\t{binds}\t0"


def test_streamed_prefill_ignores_slot_fill_copies_but_not_a_changed_kernel():
    from yunshu_verify.refequiv import trace_diff as td

    base = td.parse_dump("\n".join([_line("a"), _line("b"), _line("c")]))
    # the 11-24 GLM-5.3 A/A: one extra g1_copy, and the kernel after it inherits another binding table and barrier
    cand = td.parse_dump(
        "\n".join(
            [
                _line("a"),
                _line("g1_copybfloat16bfloat16"),
                _line("b", barrier=0, binds=11),
                _line("c"),
            ]
        )
    )
    assert not td.diff_traces(base, cand)["equal"]
    d = td.diff_streamed(base, cand, misses=(0, 1))
    assert (
        d["equal"]
        and d["ignored"] == {"base": 0, "cand": 1}
        and "slot-fill copies dropped" in td.describe(d, "prefill")
    )
    other = td.parse_dump(
        "\n".join(
            [_line("a"), _line("g1_copybfloat16bfloat16"), _line("b2"), _line("c")]
        )
    )
    assert not td.diff_streamed(base, other, misses=(0, 1))["equal"]
    wider = td.parse_dump(
        "\n".join([_line("a"), _line("b", grid="4096,1,1"), _line("c")])
    )
    assert not td.diff_streamed(base, wider, misses=(0, 1))["equal"]
    # the copies must be explained by arena loads: an added copy with no extra load, or no load data at all, is a difference
    assert not td.diff_streamed(base, cand, misses=(0, 0))["equal"]
    assert not td.diff_streamed(base, cand)["equal"]
    two = td.parse_dump(
        "\n".join(
            [
                _line("a"),
                _line("g1_copybfloat16bfloat16"),
                _line("g1_copybfloat16bfloat16"),
                _line("b"),
                _line("c"),
            ]
        )
    )
    one = td.parse_dump(
        "\n".join(
            [_line("a"), _line("g1_copybfloat16bfloat16"), _line("b"), _line("c")]
        )
    )
    assert td.diff_streamed(one, two, misses=(5, 10))[
        "equal"
    ]  # one copy per load on both sides
    assert not td.diff_streamed(one, two, misses=(5, 5))[
        "equal"
    ]  # a copy per layer added with the same loads
    assert "NOT explained" in td.describe(
        td.diff_streamed(one, two, misses=(5, 5)), "prefill"
    )


def test_streamed_copy_count_is_judged_against_two_processes_of_the_base_tree():
    from yunshu_verify.refequiv import trace_diff as td

    def trace(n_copies):
        return td.parse_dump(
            "\n".join(
                [_line("a")]
                + [_line("g1_copybfloat16bfloat16")] * n_copies
                + [_line("b")]
            )
        )

    # the 11-24 GLM-5.3 A/A: 856 vs 859 copies with equal loads; the cand equals one of the two base processes
    assert td.diff_streamed(
        trace(859), trace(856), misses=(42, 42), control=trace(856)
    )["equal"]
    assert td.diff_streamed(
        trace(856), trace(859), misses=(42, 42), control=trace(859)
    )["equal"]
    # a copy per layer added: outside both
    d = td.diff_streamed(trace(856), trace(950), misses=(42, 42), control=trace(859))
    assert (
        not d["equal"]
        and d["copies_allowed"] == [856, 859]
        and "outside" in td.describe(d, "prefill")
    )
    # a different non-copy dispatch is still a difference whatever the copies
    other = td.parse_dump("\n".join([_line("a"), _line("b2")]))
    assert not td.diff_streamed(trace(856), other, control=trace(856))["equal"]
    # no control (a base-cache hit): the per-load rule
    assert not td.diff_streamed(trace(856), trace(859), misses=(42, 42))["equal"]


def test_streams_reads_the_pinned_resident_share():
    from yunshu_verify.refequiv import runner

    assert runner._streams({"YUNSHU_ESTREAM_RESIDENT": "0.3"}, None)
    assert not runner._streams({}, {"YUNSHU_ESTREAM_RESIDENT": "0"}, None)
