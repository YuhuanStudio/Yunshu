"""The calibrate / controls / verdict flow of ``yunshu-verify quality`` on synthetic capture directories (no GPU): records on disk -> scores -> pairs ->
critical value -> verdict."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import metrics, qjudge, qstats  # noqa: E402

from yunshu_verify import quality  # noqa: E402

K = 32
WINDOWS = [f"{d}-{i}" for i in range(2) for d in ("prose", "code", "math", "zh")]
N = 800


def _ref(rng):
    out = {}
    for w in WINDOWS:
        ids = np.stack([rng.permutation(400)[:K] for _ in range(N)]).astype(np.int32)
        lp = np.log(
            np.sort(rng.dirichlet(np.ones(K) * 0.2, N), axis=1)[:, ::-1] * 0.97 + 1e-9
        ).astype(np.float32)
        out[w] = metrics.Window(
            ids,
            lp,
            rng.normal(-2.5, 1, N).astype(np.float32),
            rng.integers(0, 400, N).astype(np.int32),
        )
    return out


def _write(
    root: Path,
    server: str,
    variant: str,
    path: str,
    ref,
    noise,
    rng,
    shift=0.0,
    positions=None,
):
    d = root / server / variant / path
    d.mkdir(parents=True, exist_ok=True)
    for w, r in ref.items():
        pos = np.arange(N - 1) if positions is None else positions
        lp = (
            r.lp[pos] + rng.normal(0, noise, r.lp[pos].shape).astype(np.float32) + shift
        )
        np.savez(
            d / f"{w}.npz",
            pos=pos.astype(np.int32),
            ids=r.ids[pos],
            lp=lp,
            next_lp=r.next_lp[pos]
            + rng.normal(0, noise, len(pos)).astype(np.float32)
            + shift,
            tokens=r.tokens[pos],
            width=np.ones(len(pos), np.int8),
        )


def _arm(tmp, name, ref, noise, seed, variants=("id",), shifts=None):
    rng = np.random.default_rng(seed)
    root = tmp / name
    for p in ("prefill", "decode"):
        for v in variants:
            _write(root, "A", v, p, ref, noise, rng, (shifts or {}).get(v, 0.0))
    return root


def test_calibration_and_controls_flow(tmp_path, capsys, monkeypatch):
    rng = np.random.default_rng(0)
    ref = _ref(rng)
    dirs = {
        "base": _arm(
            tmp_path,
            "base",
            ref,
            0.01,
            1,
            variants=("id", "scale0985", "tiesrev"),
            shifts={"scale0985": 0.06},
        )
    }
    neutral = []
    for i, (name, *_rest) in enumerate(quality.NEUTRAL):
        dirs[name] = _arm(tmp_path, name, ref, 0.01, 10 + i)
        neutral.append(quality.ArmSpec(name, SimpleNamespace(key="k"), "base", {}))
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    args = SimpleNamespace(boot=60, controls=False)
    base = quality.ArmSpec("base", SimpleNamespace(key="base"), "base", {})
    code = quality.calibrate_and_controls(
        args, ctx, ref, dirs, base, neutral, [], qjudge, qstats
    )
    out = capsys.readouterr().out
    assert code == 0 and "critical value c" in out
    cal = json.loads(quality.calibration_file(ctx).read_text())
    assert cal["c"] >= cal["c0"] > 0 and set(cal["arms"]) == {
        "base",
        *(n[0] for n in quality.NEUTRAL),
    }
    # the same arms with a real shift on the logprobs of one path fail against that critical value
    cmp = quality.compare_arms(
        ref, dirs, "base", "base", "id", "base", "scale0985", {}, qjudge, 60
    )
    assert qstats.verdict_path(cmp["prefill"], cal["c"]) == "FAIL"
    # an arm bit-identical to the base on a path passes as such
    cmp = quality.compare_arms(
        ref, dirs, "base", "base", "id", "base", "id", {}, qjudge, 60
    )
    assert all(c["identical"] for c in cmp.values())


def test_arms_that_do_not_differ_make_the_calibration_inconclusive(
    tmp_path, capsys, monkeypatch
):
    rng = np.random.default_rng(3)
    ref = _ref(rng)
    dirs = {"base": _arm(tmp_path, "base", ref, 0.0, 1)}
    neutral = []
    for name, *_rest in quality.NEUTRAL:
        dirs[name] = _arm(tmp_path, name, ref, 0.0, 1)
        neutral.append(quality.ArmSpec(name, SimpleNamespace(key="k"), "base", {}))
    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    base = quality.ArmSpec("base", SimpleNamespace(key="base"), "base", {})
    code = quality.calibrate_and_controls(
        SimpleNamespace(boot=40, controls=False),
        ctx,
        ref,
        dirs,
        base,
        neutral,
        [],
        qjudge,
        qstats,
    )
    assert (
        code == quality.EXIT["INCONCLUSIVE"]
        and "too few to calibrate" in capsys.readouterr().out
    )


def _spec(name, tree):
    (tree / "python" / "yunshu_engine").mkdir(parents=True, exist_ok=True)
    return quality.ArmSpec(
        name, SimpleNamespace(key=name, path=tree, commit=name, dirty="", python=None)
    )


def test_candidate_verdict_per_path_and_missing_paths_are_inconclusive(
    tmp_path, capsys, monkeypatch
):
    rng = np.random.default_rng(5)
    ref = _ref(rng)
    base = _arm(tmp_path, "base", ref, 0.01, 1)
    cand = _arm(tmp_path, "cand", ref, 0.01, 2)  # prefill and decode only
    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    quality.calibration_file(ctx).parent.mkdir(parents=True)
    quality.calibration_file(ctx).write_text(
        json.dumps(
            dict(
                c=50.0,
                c0=40.0,
                loo_inflation=1.2,
                draws=30,
                arms=["base"],
                model="x",
                base="b",
                corpus="corpus",
                tool="1",
            )
        )
    )
    a = SimpleNamespace(
        boot=60, paths="", base="base", cand="cand", cand_mode="base", model="m"
    )
    code = quality.judge_candidate(
        a,
        ctx,
        ref,
        {"base": base, "cand": cand},
        qjudge,
        qstats,
        base=_spec("base", tmp_path / "tb"),
        cand=_spec("cand", tmp_path / "tc"),
    )
    out = capsys.readouterr().out
    assert (
        code == quality.EXIT["INCONCLUSIVE"]
    )  # rows, spec, ... were never captured: fail closed, not PASS
    assert "no records captured" in out and "prefill" in out


def test_a_candidate_pinning_another_mlx_than_its_venv_is_refused(
    tmp_path, monkeypatch
):
    """12-17: a dependency-upgrade candidate ran in the shared venv and judged bit-identical to the base."""
    import pytest

    from yunshu_verify import mlxpin
    from yunshu_verify.gpuq import InfraError

    tree = tmp_path / "cand"
    tree.mkdir()
    (tree / "pyproject.toml").write_text(
        '[tool.uv.sources]\nmlx = { git = "https://github.com/ml-explore/mlx", rev = "9898e9925aaa" }\n'
    )
    monkeypatch.setattr(
        mlxpin, "venv_mlx", lambda python=None: ("0.32.5.dev20261122", "14dc9c673")
    )
    cand = quality.ArmSpec(
        "cand",
        SimpleNamespace(commit="85d566877dea", path=tree, python=None),
        "base",
        {},
    )
    with pytest.raises(InfraError, match="pins MLX 9898e9925"):
        quality.refuse_dependency_mismatch(None, cand)
    monkeypatch.setattr(
        mlxpin, "venv_mlx", lambda python=None: ("0.33.0.dev20261214", "9898e992")
    )
    quality.refuse_dependency_mismatch(None, cand)  # its own venv matches: accepted


def test_done_marker_covers_only_the_kinds_it_holds(tmp_path):
    out = tmp_path / "A"
    out.mkdir()
    marker = out / "_done.A.0of1.json"
    ids = ("id",)
    assert not quality._done(out, "A", "0of1", ids, ("plain",))
    marker.write_text(json.dumps({"variants": ["id"], "kinds": ["plain"]}))
    assert quality._done(out, "A", "0of1", ids, ("plain",), full=False)
    assert not quality._done(out, "A", "0of1", ids, ("plain", "rows"))
    marker.write_text(json.dumps({"variants": ["id"], "kinds": ["plain", "rows"]}))
    assert quality._done(out, "A", "0of1", ids, ("plain",), full=False)
    assert quality._done(out, "A", "0of1", ids, ("plain", "rows"))
    assert not quality._done(out, "A", "0of1", ("id", "v2"), ("plain",))


def test_done_marker_without_kinds_is_a_full_run(tmp_path):
    out = tmp_path / "A"
    out.mkdir()
    (out / "_done.A.0of1.json").write_text(json.dumps({"variants": ["id"]}))
    ids = ("id",)
    assert quality._done(out, "A", "0of1", ids, ("plain", "rows"), full=True)
    assert not quality._done(out, "A", "0of1", ids, ("plain",), full=False)


def test_ensure_skips_a_finished_capture_that_covers_the_request(tmp_path):
    base = tmp_path / "armdir"
    out = base / "A"
    out.mkdir(parents=True)
    (out / "_done.A.0of1.json").write_text(
        json.dumps({"variants": ["id"], "kinds": ["plain"]})
    )
    spec = SimpleNamespace(name="cand", variants=("id",), skip=(), dir=lambda ctx: base)
    ctx = SimpleNamespace(jobs={}, model=Path("m"), timeout=5, label="quality")
    submitted = []

    class QP:
        GROUPS = {"A": ["plain", "rows"]}

    orig = (quality.SERVERS, quality._modules, quality.submit_once, quality._argv)
    try:
        quality.SERVERS = ("A",)
        quality._modules = lambda: (None, QP, None)
        quality.submit_once = lambda *a, **k: submitted.append(a)
        quality._argv = lambda *a, **k: []
        quality.ensure(ctx, spec, only=("plain",))
        assert submitted == []
        quality.ensure(ctx, spec, only=("rows",))
        assert len(submitted) == 1
    finally:
        quality.SERVERS, quality._modules, quality.submit_once, quality._argv = orig


def _verdict(tmp_path, monkeypatch, capsys, entered: bool):
    """Two paths, records inside the envelope, a candidate whose engine gained one function; ``entered``: the captures ran it."""
    ref = _ref(np.random.default_rng(5))
    base = _arm(tmp_path, "base", ref, 0.01, 1)
    cand = _arm(tmp_path, "cand", ref, 0.01, 1)
    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    monkeypatch.setattr(qjudge, "PATHS", ("prefill", "decode"))
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0, plan_sha="p")
    quality.calibration_file(ctx).parent.mkdir(parents=True)
    quality.calibration_file(ctx).write_text(
        json.dumps(dict(c=2.0, draws=30, arms=["base"], model="x", base="b", plan="p"))
    )
    specs = {n: _spec(n, tmp_path / f"tree-{n}") for n in ("base", "cand")}
    src = specs["cand"].arm.path / "python" / "yunshu_engine" / "new.py"
    src.write_text("def added(x):\n    return x + 1\n")
    (cand / "A" / "_ran.json").write_text(
        json.dumps(
            {
                "load": {"lines": {"yunshu_engine/new.py": [1, 2]}, "counters": {}},
                "plain": {
                    "lines": {"yunshu_engine/new.py": [2] if entered else []},
                    "counters": {},
                },
            }
        )
    )
    a = SimpleNamespace(
        boot=60, paths="", base="b", cand="c", cand_mode="base", model="m"
    )
    code = quality.judge_candidate(
        a, ctx, ref, {"base": base, "cand": cand}, qjudge, qstats, **specs
    )
    return code, capsys.readouterr().out, tmp_path / "cache" / "results" / "cand.json"


def test_a_pass_needs_the_captures_to_have_run_the_change(
    tmp_path, monkeypatch, capsys
):
    code, out, result = _verdict(tmp_path, monkeypatch, capsys, entered=False)
    assert code == quality.EXIT["INCONCLUSIVE"], out
    assert (
        "never ran: yunshu_engine/new.py:2 added (block, ran only while loading" in out
    )
    doc = json.loads(result.read_text())
    assert doc["overall"] == "INCONCLUSIVE" and not doc["change"]["ok"]
    assert (doc["model"], doc["base"], doc["cand"]) == ("x", "base", "cand")


def test_the_same_records_pass_when_the_change_ran(tmp_path, monkeypatch, capsys):
    code, out, _ = _verdict(tmp_path, monkeypatch, capsys, entered=True)
    assert code == quality.EXIT["PASS"], out
    assert "1 of 1 changed engine blocks ran" in out


def test_a_capture_without_executed_lines_is_taken_beside_the_old_one(
    tmp_path, monkeypatch
):
    """12-22: a traced recapture would have moved the records another verdict used as its base, because an older tool's job had rewritten the
    ``_done`` marker of a capture that did have its trace."""
    monkeypatch.setattr(quality, "ROOT", tmp_path)
    monkeypatch.setattr(quality.ArmSpec, "key", lambda self, ctx: "arm")
    spec = _spec("cand", tmp_path / "tree")
    assert quality.untraced(None, spec, ("apc",)) == []  # nothing captured yet
    out = tmp_path / "arm" / "C"
    out.mkdir(parents=True)
    (out / "_done.C.0of1.json").write_text(json.dumps({"kinds": ["apc"]}))
    assert quality.untraced(None, spec, ("apc",)) == ["C"]
    trace = {
        "load": {"lines": {}},
        "apc": {"lines": {}, "counters": {}},
        "device": "m5",
    }
    (out / "_ran.json").write_text(json.dumps(trace))
    assert quality.untraced(None, spec, ("apc",)) == []  # the marker says nothing of it
    spec.suffix = quality.TRACED
    assert spec.dir(None) == tmp_path / "arm.ran"
