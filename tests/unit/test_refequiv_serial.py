"""refequiv keeps at most one worker resident for a model whose two copies do not fit the job (11-23: Flash-Next, 190 GB host swap, job stopped)."""

from tests.unit.test_refequiv_runner import FakeWorker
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
