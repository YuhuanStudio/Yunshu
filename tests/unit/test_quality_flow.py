"""The calibrate / controls / verdict flow of ``yunshu-verify quality`` on synthetic capture directories (no GPU): records on disk -> scores -> pairs ->
critical value -> verdict."""

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import metrics, qjudge, qplan, qrule  # noqa: E402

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


def test_noise_check_and_controls_flow(tmp_path, capsys, monkeypatch):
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
    # nine arms: with 8 blocks per domain this toy fails a neutral arm now and then (real captures: 18 of 3,780 comparisons)
    arms = quality.NEUTRAL[:9]
    for i, (name, *_rest) in enumerate(arms):
        dirs[name] = _arm(tmp_path, name, ref, 0.01, 10 + i)
        neutral.append(quality.ArmSpec(name, SimpleNamespace(key="k"), "base", {}))
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    args = SimpleNamespace(boot=400, controls=False)
    base = quality.ArmSpec("base", SimpleNamespace(key="base"), "base", {})
    code = quality.check_noise(args, ctx, ref, dirs, base, neutral, [], qjudge, qrule)
    out = capsys.readouterr().out
    assert code == 0 and "must not FAIL" in out, out
    doc = json.loads(quality.noise_file(ctx).read_text())
    assert doc["ok"] and set(doc["arms"]) == {n[0] for n in arms}
    # the same arms with a real shift on the logprobs of one path fail
    cmp = quality.compare_arms(
        ref, dirs, "base", "base", "id", "base", "scale0985", {}, qjudge, 60
    )
    assert qrule.judge(cmp["prefill"], "prefill").verdict == "FAIL"
    # an arm bit-identical to the base on a path passes as such
    cmp = quality.compare_arms(
        ref, dirs, "base", "base", "id", "base", "id", {}, qjudge, 60
    )
    assert all(c["identical"] for c in cmp.values())


def test_an_arm_that_restores_at_another_place_is_compared_on_what_both_computed(
    tmp_path, capsys
):
    """n-prefill-stock and n-prefill-lanemm on Qwen3.5-9B (12-25) restored 895 tokens where the base restored 832. On any other path other positions are a fault."""
    rng = np.random.default_rng(0)
    ref = _ref(rng)
    dirs = {n: _arm(tmp_path, n, ref, 0.01, i) for i, n in enumerate(("base", "arm"))}
    for n, start in (("base", 100), ("arm", 164)):
        _write(dirs[n], "C", "id", "apc_prefill", ref, 0.01, rng, positions=np.arange(start, N - 1))  # fmt: skip
    got = quality.compare_arms(ref, dirs, "base", "base", "id", "arm", "id", {}, qjudge, 60)  # fmt: skip
    assert got["apc_prefill"]["tokens"] == len(ref) * (N - 1 - 164)
    assert "tokens both arms computed" in capsys.readouterr().out
    _write(dirs["arm"], "A", "id", "prefill", ref, 0.01, rng, positions=np.arange(64, N - 1))  # fmt: skip
    with pytest.raises(qjudge.RecordError, match="share only"):
        quality.compare_arms(ref, dirs, "base", "base", "id", "arm", "id", {}, qjudge, 60)  # fmt: skip


def test_an_arm_with_changed_weights_is_a_small_loss_and_not_noise(
    tmp_path, capsys, monkeypatch
):
    """12-24: against the exact teacher n-ulp1 FAILed long_prefill by 10 %. It has other weights, so it is not neutral; other arithmetic still must not FAIL."""
    rng = np.random.default_rng(0)
    ref = _ref(rng)
    kw = dict(variants=("id", "scale0985"), shifts={"scale0985": 0.06})
    dirs = {"base": _arm(tmp_path, "base", ref, 0.01, 1, **kw)}
    hurt = dirs["base"] / "A" / "scale0985"
    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    base = quality.ArmSpec("base", SimpleNamespace(key="base"), "base", {})
    args = SimpleNamespace(boot=200, controls=False)

    def check(name):
        """``name`` has the damaged records, n-qsa-dense sound ones."""
        for n in ("n-ulp1", "n-qsa-dense", "n-chunk768", "n-chunk1024"):
            dirs[n] = _arm(tmp_path / name, n, ref, 0.01, 12)
        shutil.rmtree(dirs[name] / "A" / "id")
        shutil.copytree(hurt, dirs[name] / "A" / "id")
        arms = [quality.ArmSpec(n, SimpleNamespace(key="k"), "base", {}) for n in ("n-ulp1", "n-qsa-dense", "n-chunk768", "n-chunk1024")]  # fmt: skip
        code = quality.check_noise(args, ctx, ref, dirs, base, arms, [], qjudge, qrule)
        return code, json.loads(quality.noise_file(ctx).read_text())

    code, doc = check("n-ulp1")
    out = capsys.readouterr().out
    assert code == 0 and doc["ok"], out
    assert "n-ulp1" in doc["changed_weights"] and "n-ulp1" not in doc["arms"]
    assert "no PASS on 0 of 3 paths" in out  # said for every neutral arm
    assert "SMALL REAL LOSSES" in out and "FAIL on" in out.split("SMALL REAL LOSSES")[1]
    code, doc = check("n-qsa-dense")
    assert code == quality.EXIT["INCONCLUSIVE"] and not doc["ok"]


def test_arms_that_do_not_differ_say_nothing_about_noise(tmp_path, capsys, monkeypatch):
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
    code = quality.check_noise(
        SimpleNamespace(boot=40, controls=False),
        ctx,
        ref,
        dirs,
        base,
        neutral,
        [],
        qjudge,
        qrule,
    )
    assert (
        code == quality.EXIT["INCONCLUSIVE"]
        and "its noise is unknown" in capsys.readouterr().out
    )


def _spec(name, tree):
    (tree / "python" / "yunshu_engine").mkdir(parents=True, exist_ok=True)
    return quality.ArmSpec(
        name, SimpleNamespace(key=name, path=tree, commit=name, dirty="", python=None)
    )


def _short(monkeypatch):
    """The short suite's part of the verdict, sound: it has its own tests (test_quality_short.py)."""
    doc = dict(paths={}, self={"base": {}, "cand": {}}, restored={})
    monkeypatch.setattr(quality.quality_short, "judge", lambda *a, **k: doc)
    monkeypatch.setattr(quality.quality_short, "lines", lambda d: ["short prompts"])
    hand = dict(paths={}, self={"base": {}, "cand": {}}, adopted={"base": 0, "cand": 0})  # fmt: skip
    monkeypatch.setattr(quality.quality_hand, "judge", lambda *a: hand)
    monkeypatch.setattr(
        quality.quality_short, "beside", lambda d: d.with_name(d.name + ".short")
    )


def _noise_doc(failing=(), arms=("n-a", "n-b", "n-c"), left_out=()):
    """The file a noise check leaves: every path judged for every arm."""
    paths = [p for p in (*qplan.PATHS, qrule.POOLED) if p not in left_out]
    one = {p: dict(verdict="FAIL" if p in failing else "PASS", t=9.0, reason="kld worse", moved=0.9) for p in paths}  # fmt: skip
    failed = [f"{a}/{p}: t 9" for a in arms for p in failing]
    return dict(ok=not failed, failed=failed, plan="p", perturbing=list(arms), arms={a: dict(paths=one) for a in arms})  # fmt: skip


def _noise_ok(ctx, ok=True):
    f = quality.noise_file(ctx)
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(_noise_doc(() if ok else ("prefill",))))


def test_candidate_verdict_per_path_and_missing_paths_are_inconclusive(
    tmp_path, capsys, monkeypatch
):
    rng = np.random.default_rng(5)
    ref = _ref(rng)
    base = _arm(tmp_path, "base", ref, 0.01, 1)
    cand = _arm(tmp_path, "cand", ref, 0.01, 2)  # prefill and decode only
    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    _noise_ok(ctx)
    monkeypatch.setattr(qrule, "positive_controls", lambda *a, **k: {})
    a = SimpleNamespace(
        boot=60, paths="", base="base", cand="cand", cand_mode="base", model="m"
    )
    code = quality.judge_candidate(
        a,
        ctx,
        ref,
        {"base": base, "cand": cand},
        qjudge,
        qrule,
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


def _stored(result: Path) -> dict:
    """The verdict's result file."""
    with result.open() as f:
        doc: dict = json.load(f)
    return doc


def _verdict(tmp_path, monkeypatch, capsys, entered: bool, sees=True, noise=True):
    """Two paths, records inside the envelope, a candidate whose engine gained one function; ``entered``: the captures ran it."""
    ref = _ref(np.random.default_rng(5))
    base = _arm(tmp_path, "base", ref, 0.01, 1)
    cand = _arm(tmp_path, "cand", ref, 0.01, 2)
    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    monkeypatch.setattr(qjudge, "PATHS", ("prefill", "decode"))
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0, plan_sha="p")
    _noise_ok(ctx, ok=noise)
    control = dict(failed=["prefill"] if sees else [], need=1, ok=sees)
    monkeypatch.setattr(qrule, "positive_controls", lambda *a, **k: {"x": control})
    _short(monkeypatch)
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
        a,
        ctx,
        ref,
        {"base": base, "cand": cand},
        qjudge,
        qrule,
        **specs,
        short_ref=tmp_path,
    )
    return code, capsys.readouterr().out, tmp_path / "cache" / "results" / "cand.json"


def test_a_candidate_that_scored_other_positions_has_no_verdict_there(
    tmp_path, monkeypatch, capsys
):
    """H127: what R2 closed must not come back: the shared positions of a candidate are no comparison. The other paths are judged."""
    make = _arm

    def other(tmp, name, ref, noise, seed, **kw):
        root = make(tmp, name, ref, noise, seed, **kw)
        start = 64 if name == "cand" else 0
        _write(root, "A", "id", "prefill", ref, noise, np.random.default_rng(1), positions=np.arange(start, N - 1))  # fmt: skip
        return root

    monkeypatch.setitem(globals(), "_arm", other)
    code, out, result = _verdict(tmp_path, monkeypatch, capsys, entered=True)
    paths = _stored(result)["paths"]
    assert code == quality.EXIT["INCONCLUSIVE"], out
    assert paths["prefill"]["verdict"] == "INCONCLUSIVE"
    assert "share only" in paths["prefill"]["reason"]
    assert paths["decode"]["verdict"] == "PASS"


def test_two_arms_that_share_nothing_are_not_identical(tmp_path):
    """H127 N1: with no shared token the noise check and the anchor said PASS."""
    rng = np.random.default_rng(0)
    ref = _ref(rng)
    half = (N - 1) // 2
    for name, spans in (("none", (0, half, half, N - 1)), ("few", (0, half + 9, half, N - 1))):  # fmt: skip
        dirs = {n: tmp_path / name / n for n in ("base", "arm")}
        for n, (low, high) in zip(dirs, (spans[:2], spans[2:]), strict=True):
            _write(dirs[n], "C", "id", "apc_prefill", ref, 0.01, rng, positions=np.arange(low, high))  # fmt: skip
        with pytest.raises(qjudge.RecordError, match="share only"):
            quality.compare_arms(ref, dirs, "base", "base", "id", "arm", "id", {}, qjudge, 60)  # fmt: skip
        with pytest.raises(qjudge.RecordError, match="share only"):
            qrule.since(ref, dirs["base"], dirs["arm"], 60)


def test_an_anchor_that_scored_other_windows_is_refused(tmp_path):
    rng = np.random.default_rng(0)
    ref = _ref(rng)
    one, other = list(ref)[:2]
    for name, w in (("anchor", one), ("cand", other)):
        _write(tmp_path / name, "A", "id", "decode", {w: ref[w]}, 0.01, rng)
    with pytest.raises(qjudge.RecordError, match="other windows"):
        qrule.since(ref, tmp_path / "anchor", tmp_path / "cand", 60)


def test_arms_whose_servers_had_other_switches_are_refused(tmp_path, monkeypatch):
    """12-25: ``MLX_ENABLE_TF32=0`` of the teacher reached the capture servers through the environment and stood in no fingerprint."""
    monkeypatch.setattr(quality, "ROOT", tmp_path)
    monkeypatch.setattr(quality.ArmSpec, "key", lambda self, ctx: self.name)
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)

    def capture(name, env=None, table="memory", asked=None):
        d = tmp_path / name / "A"
        d.mkdir(parents=True)
        (d / "_done.A.0of1.json").write_text("{}")
        (d / "_server.A.0of1.0.log").write_text(f"Qwen4 PLE: n-gram table storage {table} (auto)\n")  # fmt: skip
        if env is not None:
            (d / "_env.json").write_text(json.dumps(env))
        return quality.ArmSpec(name, SimpleNamespace(key=name), env=asked or {})

    usual = {"MLX_ENABLE_INT8_QMM": "0"}
    base = capture("base", usual)
    said = lambda s: quality.other_conditions(base, s, ctx)  # noqa: E731
    assert said(base) == [] and said(capture("alike", usual)) == []
    (why,) = said(capture("leak", usual | {"MLX_ENABLE_TF32": "0"}))
    assert "MLX_ENABLE_TF32=0 (None)" in why
    wanted = {"MLX_ENABLE_TF32": "0"}  # an arm that asks for it by name may have it
    assert said(capture("asked", usual | wanted, asked=wanted)) == []
    (why,) = said(capture("not-given", usual, asked=wanted))
    assert "MLX_ENABLE_TF32=0 was asked for, the server had None" in why
    assert "no record" in said(capture("old"))[0]
    (why,) = said(capture("ssd", usual, table="ssd-rows"))
    assert "n-gram table was in ['ssd-rows']" in why


def test_each_part_of_a_server_started_twice_is_compared_with_the_same_part(tmp_path, monkeypatch):  # fmt: skip
    """12-26: server J of the hand-over suite has a small cache in its first part and a large one in its second, and was refused."""
    monkeypatch.setattr(quality, "ROOT", tmp_path)
    monkeypatch.setattr(quality.ArmSpec, "key", lambda self, ctx: self.name)
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    first, second = ({"YUNSHU_APC_MEMORY_GB": gb} for gb in ("0.1", "8"))

    def capture(name, *parts, place=2, server="J"):
        spec = quality.ArmSpec(name, SimpleNamespace(key=name))
        d = quality.quality_short.places(spec.dir(ctx))[place] / server
        d.mkdir(parents=True)
        (d / f"_done.{server}.0of1.json").write_text("{}")
        for f, env in zip(("_env.json", "_env.1.json"), parts, strict=False):
            (d / f).write_text(json.dumps(env))
        return spec

    base = capture("base", first, second)
    said = lambda s: quality.other_conditions(base, s, ctx, suites=True)  # noqa: E731
    assert said(capture("alike", first, second)) == []
    (why,) = said(capture("part-2", first, second | {"MLX_ENABLE_TF32": "0"}))
    assert "J/_env.1.json: " in why and "MLX_ENABLE_TF32=0 (None)" in why
    (why,) = said(capture("part-1", first | {"MLX_ENABLE_TF32": "0"}, second))
    assert "_env.1.json" not in why and "MLX_ENABLE_TF32=0 (None)" in why
    (why,) = said(capture("one-part", first))  # its second part left no record
    assert "YUNSHU_APC_MEMORY_GB=0.1 (8)" in why
    assert "no record" in said(capture("none"))[0]
    # a server whose two parts have the same settings, captured when one record stood for both
    for place, server in ((0, "F"), (1, "I")):
        capture("base", first, place=place, server=server)
        assert said(capture(f"new-{server}", first, first, place=place, server=server)) == []  # fmt: skip
        leak = capture(f"leak-{server}", first | {"MLX_ENABLE_TF32": "0"}, place=place, server=server)  # fmt: skip
        assert len(said(leak)) == 1


def test_the_run_and_the_change_are_told_apart_on_concurrent_rows(tmp_path, monkeypatch):  # fmt: skip
    rng = np.random.default_rng(0)
    ref = _ref(rng)
    monkeypatch.setattr(quality, "ROOT", tmp_path)
    monkeypatch.setattr(quality.ArmSpec, "key", lambda self, ctx: self.arm.key)
    base = _spec("base", tmp_path / "tree")
    dirs = {n: tmp_path / n for n in ("base", "cand")}
    for n in dirs:
        _write(dirs[n], "A", "id", "rows", ref, 0.01, rng)
    scores = [qjudge.arm_scores(ref, dirs[n], "id", "rows") for n in dirs]
    rows = dict(cmp=qjudge.compare_scores(*scores, boot=60))
    say = lambda: quality.rows_spread(None, ref, base, dirs, rows, qjudge)[0]  # noqa: E731
    assert "was not captured twice" in say()
    second = quality.again(base).dir(None)
    assert second == tmp_path / "base.again"
    _write(second, "A", "id", "rows", ref, 0.01, rng)
    assert "two captures of the base differ at 100 %" in say()
    shutil.copytree(dirs["base"], second, dirs_exist_ok=True)
    assert "IT IS THE CHANGE" in say()
    rows["cmp"]["identical"] = True
    assert quality.rows_spread(None, ref, base, dirs, rows, qjudge) == []


def test_a_pass_needs_the_captures_to_have_run_the_change(
    tmp_path, monkeypatch, capsys
):
    code, out, result = _verdict(tmp_path, monkeypatch, capsys, entered=False)
    assert code == quality.EXIT["INCONCLUSIVE"], out
    assert (
        "never ran: yunshu_engine/new.py:2 added (block, ran only while loading" in out
    )
    doc = _stored(result)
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
    spec.suffix = ".ran"
    assert spec.dir(None) == tmp_path / "arm.ran"


def test_a_verdict_whose_positive_control_is_missed_is_not_a_pass(
    tmp_path, monkeypatch, capsys
):
    code, out, _ = _verdict(tmp_path, monkeypatch, capsys, entered=True, sees=False)
    assert code == quality.EXIT["INCONCLUSIVE"] and "could not see a loss" in out


@pytest.mark.parametrize("noise", ["bad", "none"])
def test_what_is_identical_everywhere_passes_without_a_noise_check(tmp_path, monkeypatch, capsys, noise):  # fmt: skip
    """H133 K3: a noise check that does not hold, or was never made, says nothing about records that are the same."""
    make = _arm
    monkeypatch.setitem(globals(), "_arm", lambda tmp, name, ref, amount, seed, **k: make(tmp, name, ref, amount, 1, **k))  # fmt: skip
    if noise == "none":
        monkeypatch.setattr(quality, "noise_file", lambda ctx: tmp_path / "nowhere" / "n.json")  # fmt: skip
        monkeypatch.setitem(globals(), "_noise_ok", lambda ctx, ok=True: None)
    code, out, _ = _verdict(tmp_path, monkeypatch, capsys, entered=True, noise=False)
    assert code == quality.EXIT["PASS"] and "IDENTICAL: every judged path" in out, out
    assert "READ THIS VERDICT BY HAND" not in out


def test_a_path_that_is_missing_or_differs_is_not_identical(tmp_path, monkeypatch, capsys):  # fmt: skip
    make = _arm

    def other(tmp, name, ref, noise, seed, **kw):
        root = make(tmp, name, ref, noise, 1, **kw)
        if name == "cand":
            _write(root, "A", "id", "decode", ref, noise, np.random.default_rng(9))
        return root

    monkeypatch.setitem(globals(), "_arm", other)
    monkeypatch.setitem(globals(), "_noise_ok", _failing("decode"))
    code, out, _ = _verdict(tmp_path, monkeypatch, capsys, entered=True)
    assert code == quality.EXIT["INCONCLUSIVE"] and "IDENTICAL:" not in out, out
    assert "does not hold on this model where the candidate moves it: decode:" in out


def _failing(*paths, **kw):
    def write(ctx, ok=True):
        f = quality.noise_file(ctx)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(_noise_doc(paths, **kw)))

    return write


def test_a_failed_noise_check_counts_only_where_the_candidate_moves(tmp_path, monkeypatch, capsys):  # fmt: skip
    """Lead, 12-26. The candidate moves ``decode`` alone."""
    make = _arm

    def other(tmp, name, ref, noise, seed, **kw):
        root = make(tmp, name, ref, noise, 1, **kw)
        if name == "cand":
            _write(root, "A", "id", "decode", ref, noise, np.random.default_rng(9))
        return root

    monkeypatch.setitem(globals(), "_arm", other)

    def verdict(where, *paths, **kw):
        monkeypatch.setitem(globals(), "_noise_ok", _failing(*paths, **kw))
        (tmp_path / where).mkdir()
        code, out, _ = _verdict(tmp_path / where, monkeypatch, capsys, entered=True)
        return {v: k for k, v in quality.EXIT.items()}[code], out

    assert verdict("unmoved", "prefill")[0] == "PASS"  # it fails where nothing moves
    assert verdict("moved", "prefill", "decode")[0] == "INCONCLUSIVE"
    assert (
        verdict("together", qrule.POOLED)[0] == "INCONCLUSIVE"
    )  # it moves with decode
    got, out = verdict("unseen", left_out=("decode",))
    assert got == "INCONCLUSIVE" and "decode: no neutral arm was judged on it" in out


def test_a_path_that_was_not_captured_and_rows_that_differ_are_moved():
    doc = _noise_doc(("rows",))
    assert qrule.unreliable(doc, set()) == []
    assert qrule.unreliable(doc, {"decode"}) == []
    assert "rows: a neutral arm FAILs it" in qrule.unreliable(doc, {"rows", "decode"})[0]  # fmt: skip
    assert qrule.unreliable(dict(ok=False, failed=["never checked"]), {"rows"}) == ["never checked"]  # fmt: skip
    # an arm that moves nothing is no witness
    assert "no neutral arm perturbs it" in qrule.unreliable(_noise_doc() | dict(perturbing=[]), {"rows"})  # fmt: skip


def test_a_path_without_records_is_moved(tmp_path, monkeypatch, capsys):
    """Not captured is not unmoved: the noise check of that path counts, and the path itself has no verdict."""
    make = _arm

    def other(tmp, name, ref, noise, seed, **kw):
        root = make(tmp, name, ref, noise, 1, **kw)
        if name == "cand":
            shutil.rmtree(root / "A" / "id" / "decode")
        return root

    monkeypatch.setitem(globals(), "_arm", other)
    monkeypatch.setitem(globals(), "_noise_ok", _failing("decode"))
    code, out, _ = _verdict(tmp_path, monkeypatch, capsys, entered=True)
    assert code == quality.EXIT["INCONCLUSIVE"] and "no records captured" in out
    assert "decode: a neutral arm FAILs it" in out and "IDENTICAL:" not in out


def test_the_noise_check_judges_the_decode_paths_together(tmp_path):
    """H133 K2: a verdict counts them, and a sound arm failed there unseen."""
    rng = np.random.default_rng(0)
    ref = _ref(rng)
    dirs = {n: tmp_path / n for n in ("base", "arm")}
    for i, n in enumerate(dirs):
        for p in ("decode", "spec"):
            _write(dirs[n], "A", "id", p, ref, 0.01, np.random.default_rng(i))
    per = quality.compare_arms(ref, dirs, "base", "base", "id", "arm", "id", {}, qjudge, 60)  # fmt: skip
    assert per[qrule.POOLED]["tokens"] == per["decode"]["tokens"] + per["spec"]["tokens"]  # fmt: skip
    assert qrule.POOLED in qrule.noise_check({"n-a": per})["arms"]["n-a"]["paths"]
    same = quality.compare_arms(ref, dirs, "base", "base", "id", "base", "id", {}, qjudge, 60)  # fmt: skip
    assert qrule.POOLED not in same


def test_a_model_the_rule_does_not_hold_on_gets_no_pass(tmp_path, monkeypatch, capsys):
    code, out, _ = _verdict(tmp_path, monkeypatch, capsys, entered=True, noise=False)
    assert code == quality.EXIT["INCONCLUSIVE"]
    assert "prefill: a neutral arm FAILs it (n-a t 9.0 kld worse" in out
    assert "decode: a neutral arm" not in out


def test_the_neutral_arms_of_a_run_can_be_named():
    from yunshu_verify.gpuq import InfraError

    assert quality.chosen_neutral("") == quality.NEUTRAL[:3]
    assert quality.CONTROL_HOST in {n[0] for n in quality.chosen_neutral("")}
    assert [n[0] for n in quality.chosen_neutral("n-qsa-dense", controls=True)] == [
        "n-qsa-dense",
        quality.CONTROL_HOST,
    ]
    got = quality.chosen_neutral("n-ulp2,n-qsa-dense")
    assert [n[0] for n in got] == ["n-ulp2", "n-qsa-dense"]
    with pytest.raises(InfraError, match="n-nope"):
        quality.chosen_neutral("n-ulp1,n-nope")


def test_the_report_says_what_a_pass_could_not_have_seen(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(qrule, "MARGIN", dict.fromkeys(qrule.MARGIN, (9.0, 9.0)))
    monkeypatch.setattr(qrule, "C", 50.0)
    arm = _arm

    def other(tmp, name, ref, noise, seed, **kw):
        return arm(tmp, name, ref, noise, 2 if name == "cand" else seed, **kw)

    monkeypatch.setitem(globals(), "_arm", other)
    _, out, _ = _verdict(tmp_path, monkeypatch, capsys, entered=True)
    assert "A PASS is not 'no loss'" in out


def test_a_fail_of_the_short_suite_fails_a_change_and_what_it_cannot_decide_is_read_by_hand(
    tmp_path, monkeypatch, capsys
):
    """Lead, 12-24, after the calibration."""
    real = quality.judge_candidate

    def row(verdict):
        judged = dict(t=0.0, cell="", upper=(0.0, 0.0), detects=(0.0, 0.0), verdict=verdict)  # fmt: skip
        cmp = dict(identical=False, tokens=9, base=dict(kld=0.1, top1=1.0), cand=dict(kld=0.1, top1=1.0))  # fmt: skip
        return dict(verdict=verdict, reason="foreign state", cmp=cmp, judged=judged)

    def judge(name, level="change", hand=None, refusal=()):
        doc = dict(paths={"hand_serve": row(hand)} if hand else {}, self={"base": {}, "cand": {}}, adopted={"base": 0, "cand": 0})  # fmt: skip

        def run(a, ctx, *rest, **k):
            ctx.level = level
            monkeypatch.setattr(quality.quality_hand, "judge", lambda *a: doc)
            monkeypatch.setattr(quality.quality_short, "reasons", lambda *a: list(refusal))  # fmt: skip
            return real(a, ctx, *rest, **k)

        monkeypatch.setattr(quality, "judge_candidate", run)
        (tmp_path / name).mkdir()
        code, out, result = _verdict(tmp_path / name, monkeypatch, capsys, entered=True)
        return code, out, _stored(result)

    code, out, doc = judge("fail", hand="FAIL")
    assert code == quality.EXIT["FAIL"], out
    code, out, doc = judge("undecided", hand="INCONCLUSIVE")
    assert code == quality.EXIT["PASS"], out
    assert "READ BY HAND" in out and doc["read_by_hand"] == ["hand_serve: INCONCLUSIVE foreign state"]  # fmt: skip
    # worse than its own cold run, and the base is not
    assert judge("own", refusal=["worse than in one span"])[0] == quality.EXIT["INCONCLUSIVE"]  # fmt: skip
    code, out, doc = judge("release", level="release", hand="INCONCLUSIVE")
    assert code == quality.EXIT["INCONCLUSIVE"]
    assert any("hand_serve" in r for r in doc["reasons"])


def test_a_verdict_says_how_many_neutral_arms_stand_behind_it(tmp_path, monkeypatch, capsys):  # fmt: skip
    def checked(n):
        def write(ctx, ok=True):
            f = quality.noise_file(ctx)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(_noise_doc(arms=[f"x{i}" for i in range(n)])))

        return write

    for n, by_hand in ((1, True), (3, False)):
        monkeypatch.setitem(globals(), "_noise_ok", checked(n))
        (tmp_path / str(n)).mkdir()
        _, out, _ = _verdict(tmp_path / str(n), monkeypatch, capsys, entered=True)
        assert f"noise check: {n} neutral" in out
        assert ("READ THIS VERDICT BY HAND" in out) is by_hand


def test_the_short_prompts_can_be_left_out_of_a_change_but_not_of_a_release(
    tmp_path, monkeypatch, capsys
):
    real = quality.judge_candidate

    def judge(level):
        def run(a, ctx, *rest, **k):
            ctx.level, a.skip_short = level, True
            return real(a, ctx, *rest, **{**k, "short_ref": None})

        monkeypatch.setattr(quality, "judge_candidate", run)
        (tmp_path / level).mkdir()
        return _verdict(tmp_path / level, monkeypatch, capsys, entered=True)

    code, out, _ = judge("change")
    assert code == quality.EXIT["PASS"] and "left out (--skip-short)" in out
    code, out, result = judge("release")
    assert code == quality.EXIT["INCONCLUSIVE"]
    assert any("--skip-short" in r for r in _stored(result)["reasons"])


def test_a_release_needs_the_long_term_anchor(tmp_path, monkeypatch, capsys):
    real = quality.judge_candidate

    def at_release(a, ctx, *rest, **k):
        ctx.level = "release"
        return real(a, ctx, *rest, **k)

    monkeypatch.setattr(quality, "judge_candidate", at_release)
    code, out, _ = _verdict(tmp_path, monkeypatch, capsys, entered=True)
    assert code == quality.EXIT["INCONCLUSIVE"]
    assert "a release needs the long-term comparison" in out


def test_a_capture_declares_what_captures_like_it_used(tmp_path):
    """B-535: 107 GB from the file sizes for jobs that use 60."""

    label = "quality-x-abc123-fn"

    def argv(server, model="/m/fn", **kw):
        extra = [x for k, v in kw.items() for x in (f"--{k}", v)]
        return ["env", "python", "--model", model, "--server", server, *extra]

    def job(i, cmd, peak, state="done"):
        doc = dict(cmd=cmd, peak_gb=peak, state=state, ended=1.0, label=label)
        (tmp_path / f"{i}-quality-x.json").write_text(json.dumps(doc))

    gq = SimpleNamespace(jobs_dir=tmp_path)

    def gb(argv, estimate, ceiling=0.0):
        return quality.declared_gb(gq, argv, label, estimate, ceiling)[0]

    assert gb(argv("A"), 107.0) == 107.0  # nothing known yet
    job(1, argv("A"), 57.2)
    job(2, argv("A"), 60.0)
    job(3, argv("B"), 90.0)
    job(4, argv("A", model="/m/other"), 99.0)
    job(5, argv("ref", shard="4/5"), 80.0)
    assert gb(argv("A"), 107.0) == 63.0
    assert gb(argv("A"), 33.0) == 63.0
    assert gb(argv("A", level="release"), 107.0) == 107.0
    assert gb(argv("ref", shard="0/5"), 107.0) == 107.0
    # stopped at 85 GB: it needs at least that, so the declaration goes up with it
    job(6, argv("A"), 85.0, "failed")
    assert gb(argv("A"), 107.0) == 90.0
    # other settings are another need: a table on the SSD says nothing about one in memory
    ssd = [*argv("D"), "--env", "YUNSHU_PLE_STORAGE=ssd"]
    job(8, ssd, 40.0)
    assert gb(argv("D"), 107.0) == 107.0
    assert gb(ssd, 107.0) == 42.0
    # a kind whose every job failed still says what it used: SPEC-148 step 1 measured the 27B hand cell declaring
    # the 33 GB weights estimate on five successive rounds (peaks 41.7, 44.7, 43.7) because no job of that kind was
    # ever ``done``, and swapping 15.9 and 27.1 GB while it waited. A failed capture was stopped by memory, so its
    # peak is the one that counts.
    job(7, argv("C"), 20.0, "failed")
    assert gb(argv("C"), 107.0) == 21.0
    # the measured peak wins over the estimate downwards too
    job(9, argv("ref", shard="2/5"), 30.0)
    assert gb(argv("ref", shard="2/5"), 40.0) == 32.0


def test_a_capture_is_not_matched_by_another_cells_name_or_workload(tmp_path):
    """SPEC-182 item 1, the defect this rule was fixed for: a declaration read over the whole queue came out *worse* than the 60 GB it
    replaced. ``kldcap.qrun --server B`` is the command of many captures — the reference of 12-06, the candidate of 12-24, a cell on a
    different workload — so a key of command only matched 244 of them and declared 65 GB for a cell that had measured 41.5. Measured over
    the real queue's 38 788 records: the stem and the workload separate them."""

    argv = [
        "env",
        "python",
        "--model",
        "/m/q4",
        "--server",
        "B",
        "--paths",
        "long,spec",
    ]
    name = "Qwen4-35B-A3B-oQ4e-mtp"

    def job(i, label, peak, cmd=None, created=1.0):
        (tmp_path / f"{i}.json").write_text(
            json.dumps(
                dict(
                    cmd=cmd or argv,
                    label=label,
                    peak_gb=peak,
                    state="done",
                    ended=created,
                    created=created,
                )
            )
        )

    gq = SimpleNamespace(jobs_dir=tmp_path)
    # the cell asking: 12-28's B on Qwen4, 41.5 GB
    ask_label = f"quality149same-base-B-284799-{name}"
    assert quality.capture_stem(ask_label) == "quality149same-base-B"
    # ... a different stem under the same command, from an older series of code that held 62.9
    job(1, f"quality-base-B-0b72ff-{name}", 62.7)
    # ... the same stem but another workload, which holds another number of bytes
    job(2, ask_label, 58.2, cmd=[*argv, "--paths", "plain,rows,chunk"])
    # a cell with a name inside the stem only, no tail to strip
    job(3, "quality-cand-B", 62.6)

    assert (
        quality.declared_gb(gq, argv, ask_label, 60.0)[0] == 60.0
    )  # first of its kind
    # its own measurement, once it has one, is what it declares
    job(4, ask_label, 41.5, created=2.0)
    assert quality.declared_gb(gq, argv, ask_label, 60.0) == (
        44.0,
        "this cell measured 41.5 GB over the newest 1 capture(s) x 1.05",
    )
    # the candidate's stem asks for itself and gets its own number, not this cell's
    cand = f"quality149same-cand-B-284799-{name}"
    job(5, cand, 52.9)
    assert quality.declared_gb(gq, argv, cand, 60.0)[0] == 56.0


def test_only_the_newest_captures_of_a_cell_are_its_history(tmp_path):
    """Three runs of cell A with byte-identical commands peaked at 52.0 (1227-131157, snapshot ec1cdb5517a7), 40.7 (1224-174753,
    67fb2ecbbd03) and 40.4 (1228-024259, 143a550c2d93). One identical command holds 11.6 GB more under one snapshot of the code than
    under another, and not in one direction — so the history is bounded to the newest records, and the code is what moved."""

    argv = [
        "env",
        "python",
        "--model",
        "/m/q4",
        "--server",
        "A",
        "--paths",
        "plain,rows,chunk",
    ]
    label = "quality-base-A-67fb2e-m"
    gq = SimpleNamespace(jobs_dir=tmp_path)

    def job(i, peak, created):
        (tmp_path / f"{i}.json").write_text(
            json.dumps(
                dict(
                    cmd=argv,
                    label=label,
                    peak_gb=peak,
                    state="done",
                    ended=created,
                    created=created,
                )
            )
        )

    for i, (peak, when) in enumerate(
        [
            (52.0, 1.0),
            (40.7, 2.0),
            (40.4, 3.0),
            (41.2, 4.0),
            (40.9, 5.0),
            (41.0, 6.0),
            (40.6, 7.0),
            (41.4, 8.0),
            (41.1, 9.0),
        ],
        1,
    ):
        job(i, peak, when)
    # the 52.0 of the older code is the oldest and falls out of the newest eight
    assert quality.capture_peaks(gq, quality._capture_kind(argv, label)) == [
        41.1,
        41.4,
        40.6,
        41.0,
        40.9,
        41.2,
        40.4,
        40.7,
    ]
    assert quality.declared_gb(gq, argv, label, 60.0)[0] == 44.0
    # a cell with a short history keeps all of it, high peak and all
    assert quality.declared_gb(gq, [*argv, "--variants", "id"], label, 60.0)[0] == 60.0
    # and the bound is a count, not a date: an hour of captures is a history, a month of old code is not
    assert quality.HISTORY_RECORDS == 8


def test_the_declaration_says_where_its_number_came_from(tmp_path):
    """SPEC-182 item 1: a declaration nobody can trace is a declaration people stop trusting — so every one carries its reason."""

    gq = SimpleNamespace(jobs_dir=tmp_path)
    argv = ["env", "python", "--model", "/m/fn", "--server", "B"]
    label = "quality-x-abc123-fn"
    gb, why = quality.declared_gb(gq, argv, label, 107.0)
    assert (gb, why) == (
        107.0,
        "first capture of this kind on record: the file-size estimate 107 GB",
    )

    def job(i, peak, state="done"):
        (tmp_path / f"{i}-quality-x.json").write_text(
            json.dumps(
                dict(cmd=argv, peak_gb=peak, state=state, ended=1.0, label=label)
            )
        )

    job(1, 40.4)
    gb, why = quality.declared_gb(gq, argv, label, 107.0)
    assert (gb, why) == (
        43.0,
        "this cell measured 40.4 GB over the newest 1 capture(s) x 1.05",
    )

    # a rising history: the newest and highest is the one that counts, not the first
    job(2, 44.9)
    job(3, 42.1)
    assert quality.declared_gb(gq, argv, label, 107.0) == (
        48.0,
        "this cell measured 44.9 GB over the newest 3 capture(s) x 1.05",
    )

    # a job the memory stopped is evidence, and the reason says so by counting it
    job(4, 51.2, "failed")
    assert (
        quality.declared_gb(gq, argv, label, 107.0)[1]
        == "this cell measured 51.2 GB over the newest 4 capture(s) x 1.05"
    )

    # a record that never ended (killed with the machine, no peak) says nothing
    (tmp_path / "5-crashed.json").write_text(json.dumps(dict(cmd=argv, state="queued")))
    (tmp_path / "6-nopeak.json").write_text(
        json.dumps(dict(cmd=argv, ended=1.0, peak_gb=None))
    )
    assert quality.declared_gb(gq, argv, label, 107.0)[0] == 54.0

    # a caller's --mem-gb caps every cell: the reason warns when that puts it under a real peak
    assert quality.declared_gb(gq, argv, label, 107.0, 46.0) == (
        46.0,
        "this cell measured 51.2 GB over the newest 4 capture(s) x 1.05; held to the caller's --mem-gb 46 GB, below a peak this cell reached: swap risk",
    )
    # and leaves a declaration under it alone
    lo = [*argv, "--level", "release"]
    (tmp_path / "7-low.json").write_text(
        json.dumps(dict(cmd=lo, peak_gb=20.0, state="done", ended=1.0, label=label))
    )
    assert quality.declared_gb(gq, lo, label, 107.0, 46.0) == (
        21.0,
        "this cell measured 20.0 GB over the newest 1 capture(s) x 1.05",
    )


def test_an_archived_capture_still_counts(tmp_path):
    """The queue moves finished jobs to ``archive``: a capture that only reads ``jobs/`` forgets every peak it ever measured."""

    argv = ["env", "python", "--model", "/m/fn", "--server", "L"]
    label = "quality-x-abc123-fn"
    arc = tmp_path / "archive"
    arc.mkdir()
    (arc / "old-quality-x.json").write_text(
        json.dumps(dict(cmd=argv, peak_gb=41.1, state="done", ended=1.0, label=label))
    )
    (tmp_path / "new-quality-x.json").write_text(
        json.dumps(dict(cmd=argv, peak_gb=41.3, state="done", ended=1.0, label=label))
    )
    assert quality.declared_gb(
        SimpleNamespace(jobs_dir=tmp_path), argv, label, 107.0
    ) == (
        44.0,
        "this cell measured 41.3 GB over the newest 2 capture(s) x 1.05",
    )


def _short_trace(tmp_path, monkeypatch, level):
    """The captures of the short suite ran the candidate's new function; whether the main ones did is ``_verdict``'s ``entered``."""
    short = tmp_path / "cand.short"  # as ``_short`` places it
    (short / "H").mkdir(parents=True)
    lines = {"lines": {"yunshu_engine/new.py": [2]}, "counters": {}}
    (short / "H" / "_ran.json").write_text(json.dumps({"shortturn": lines}))
    real = quality.judge_candidate

    def run(a, ctx, *rest, **k):
        ctx.level = level
        return real(a, ctx, *rest, **k)

    monkeypatch.setattr(quality, "judge_candidate", run)


def test_a_change_only_the_short_suite_ran_is_not_a_pass(tmp_path, monkeypatch, capsys):
    """H85 M1: its captures were evidence for a verdict it has no part in."""
    _short_trace(tmp_path, monkeypatch, "change")
    code, out, result = _verdict(tmp_path, monkeypatch, capsys, entered=False)
    assert code == quality.EXIT["INCONCLUSIVE"], out
    assert "ran in the short suite alone" in out and "yunshu_engine/new.py" in out
    assert not _stored(result)["change"]["ok"]


def test_a_release_counts_what_the_short_suite_ran(tmp_path, monkeypatch, capsys):
    _short_trace(tmp_path, monkeypatch, "release")
    _, out, result = _verdict(tmp_path, monkeypatch, capsys, entered=False)
    assert _stored(result)["change"]["ok"], out


def test_a_short_suite_that_cannot_be_judged_leaves_the_main_verdict(
    tmp_path, monkeypatch, capsys
):
    """H85 M2: one failed capture of the short suite stopped every verdict."""
    real = quality.judge_candidate

    def judge(name, level="change", **extra):
        def run(a, ctx, *rest, **k):
            ctx.level = level
            if not extra:

                def broken(*a, **k):
                    raise qjudge.RecordError("no records of both arms")

                monkeypatch.setattr(quality.quality_short, "judge", broken)
            return real(a, ctx, *rest, **k, **extra)

        monkeypatch.setattr(quality, "judge_candidate", run)
        (tmp_path / name).mkdir()
        return _verdict(tmp_path / name, monkeypatch, capsys, entered=True)

    failed = ["cand/I: job 1223-1 failed rc=1: 0 checkpoints evicted"]
    code, out, _ = judge("job", short_bad=failed)
    assert code == quality.EXIT["PASS"], out
    assert "READ BY HAND" in out and "0 checkpoints evicted" in out
    code, out, _ = judge("records")
    assert code == quality.EXIT["PASS"], out
    assert "it could not be judged: no records of both arms" in out
    with pytest.raises(qjudge.RecordError):
        judge("release", level="release")


def test_failed_jobs_of_the_short_suite_are_collected_apart(tmp_path, monkeypatch):
    """The whole of ``run``: the main jobs are sound, one of the short suite fails."""
    from types import SimpleNamespace as N

    monkeypatch.setattr(quality, "ROOT", tmp_path)
    states = {"main-1": "done", "short-1": "failed"}
    gq = N(
        wait=lambda j: N(state=states[j], rc=int(states[j] != "done")),
        log_tail=lambda j, n: "0 checkpoints evicted",
        jobs_dir=tmp_path,
    )
    seen = {}
    monkeypatch.setattr(quality, "Gpuq", lambda: gq)
    monkeypatch.setattr(quality, "model_dir", lambda m: tmp_path)
    monkeypatch.setattr(quality.abkld, "applicable", lambda *a: None)
    monkeypatch.setattr(quality.abkld, "checkpoint_identity", lambda m: "ident")
    monkeypatch.setattr(quality, "check_base_ancestor", lambda *a: None)
    monkeypatch.setattr(quality, "resolve_arm", lambda n, r, **k: _spec(n, tmp_path / n).arm)  # fmt: skip
    monkeypatch.setattr(quality, "refuse_dependency_mismatch", lambda *a: None)
    monkeypatch.setattr(quality, "untraced", lambda *a: [])
    monkeypatch.setattr(quality.ArmSpec, "key", lambda self, ctx: self.name)
    monkeypatch.setattr(quality.quality_teacher, "ensure", lambda ctx, suite: ctx.jobs.update({"main-1": "ref"}) or tmp_path)  # fmt: skip
    asked: list = []
    monkeypatch.setattr(quality, "ensure", lambda ctx, spec, only=(): asked.append((spec.name, spec.dir(ctx).name, only)))  # fmt: skip
    monkeypatch.setattr(quality.quality_short, "ensure", lambda ctx, *a: ctx.jobs.update({"short-1": "cand/I"}))  # fmt: skip
    monkeypatch.setattr(quality.quality_texts, "ensure", lambda ctx, arms: tmp_path)
    monkeypatch.setattr(quality.quality_short, "teacher_root", lambda ctx: tmp_path)
    looked: list = []
    monkeypatch.setattr(quality, "capture_health", lambda gq, d: looked.extend(d) or ([], dict(jobs=1, contended=0, max_job_swap_mb=0.0)))  # fmt: skip
    whole: list = []
    monkeypatch.setattr(qjudge, "check_whole", lambda ref, d, paths: whole.append(d.name))  # fmt: skip
    monkeypatch.setattr(qjudge, "load_ref", lambda d: {})
    monkeypatch.setattr(quality, "judge_candidate", lambda *a, **k: seen.update(k) or 0)
    a = N(
        model="m", base="b", cand="c", calibrate=False, controls=False, paths="", no_wait=False, mem_gb=1.0,
        priority=0, timeout=1.0, cand_mode="base", cand_env=[], boot=60, level="change",
    )  # fmt: skip
    assert quality.run(a) == 0
    assert seen["texts"] is True  # long_prefill is judged by text
    assert whole == ["base", "cand"]
    # the concurrent rows of the base, a second time and in a place of their own
    assert ("again", "again.again", ("rows",)) in asked  # the key is the name here
    for arm in ("base", "cand"):  # a failed capture of the texts is found
        assert quality.quality_texts.beside(tmp_path / arm) in looked
    assert len(seen["short_bad"]) == 1 and "0 checkpoints evicted" in seen["short_bad"][0]  # fmt: skip
    a.level = "release"
    seen.clear()
    assert quality.run(a) == quality.EXIT["INCONCLUSIVE"] and not seen
    a.level = "change"
    with monkeypatch.context() as m:
        for bad in (("again", False), ("cand", True)):  # the suites beside too
            m.setattr(quality, "other_conditions", lambda b, s, ctx, suites=False: ["other"] * ((s.name, suites) == bad))  # fmt: skip  # noqa: B023
            assert quality.run(a) == quality.EXIT["INCONCLUSIVE"] and not seen

    def short(*args):
        raise qjudge.RecordError("decode/x holds 5 steps")

    monkeypatch.setattr(qjudge, "check_whole", short)
    assert quality.run(a) == quality.EXIT["INCONCLUSIVE"] and not seen


def test_the_teacher_does_not_depend_on_the_base_or_on_the_paths_of_the_plan(
    monkeypatch,
    tmp_path,
):
    from kldcap import qask

    from yunshu_verify import quality_teacher as qt

    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0, plan_sha="p")
    main, short = (qt.root(ctx, s) for s in ("main", "short"))
    assert main.name.startswith("teacher-main-") and short.name.startswith(
        "teacher-short-"
    )
    ctx.plan_sha = "another plan of the arms"
    assert qt.root(ctx, "main") == main
    ctx.corpus_sha = "other texts"
    assert qt.root(ctx, "main") != main and qt.root(ctx, "short") == short
    monkeypatch.setattr(qask, "sha", lambda **kw: "other conversations")
    assert qt.root(ctx, "short") != short
    ctx.corpus_sha = "corpus"
    from tests.support.quality_identity_support import edit, sources

    source = sources(tmp_path, monkeypatch)
    edit(source, "qplan", "canonical")
    assert qt.root(ctx, "main") != main


def _weights(tmp_path, gib):
    f = tmp_path / "model.safetensors"
    with f.open("wb") as h:
        h.truncate(int(gib * 2**30))  # sparse
    return tmp_path


def test_a_checkpoint_too_large_for_the_teacher_keeps_the_older_reference(tmp_path):
    from yunshu_verify import quality_teacher as qt

    (tmp_path / "qwen4").mkdir()
    (tmp_path / "fn").mkdir()
    small, large = _weights(tmp_path / "qwen4", 32.8), _weights(tmp_path / "fn", 77)
    # the peaks measured on Qwen4-35B-A3B: 55 and, with the 65K window, 70 GB
    assert qt.too_large(small) is None
    assert 55 <= qt.needs_gb(small) < 60 and 70 <= qt.needs_gb(small, True) < 76
    assert "fn" in str(qt.too_large(large))
    ctx = quality.Ctx(small, "ident", "corpus", None, 1.0)
    with_teacher = quality.noise_file(ctx)
    ctx.older_ref = "too large"
    assert quality.noise_file(ctx) != with_teacher


def test_the_teacher_of_the_65k_window_declares_its_own_memory(tmp_path, monkeypatch):
    from yunshu_verify import quality_teacher as qt

    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    ctx = quality.Ctx(_weights(tmp_path, 32.8), "ident", "corpus", None, 54.0)
    asked = []
    monkeypatch.setattr(quality, "submit_once", lambda c, label, what, argv, t, estimate, stall_min: asked.append((what, argv, estimate, stall_min)))  # fmt: skip
    root = qt.ensure(ctx, "main")
    assert [a[0] for a in asked] == [f"teacher/main {k}of5" for k in range(5)]
    assert all("MLX_ENABLE_TF32=0" in a[1] for a in asked)
    assert asked[-1][2] > asked[0][2]
    # one silent 65K window took longer than ten minutes: only the job's own time limit ends it
    assert asked[0][3] == 10 and asked[-1][3] == ctx.timeout * 1.75
    (root / "t0" / "_done.teacher.0of5.json").write_text("{}")
    asked.clear()
    qt.ensure(ctx, "main")
    assert len(asked) == 4


def test_a_path_that_passes_close_to_a_limit_is_named():
    def j(t, upper, verdict="PASS"):
        return dict(verdict=verdict, t=t, cell="top1", upper=upper, detects=(0, 0))

    kld, top1 = qrule.MARGIN["prefill"]
    judged = {
        "prefill": j(3.48, (0.0, 0.0)),
        "chunk": j(3.3, (0.96 * kld, 0.0)),
        "decode": j(0.1, (0.0, 0.0)),
        "long_prefill": j(3.6, (0.0, 0.0), "FAIL"),
        "short_turn": j(0.1, (9.0, 9.0)),
    }
    got = quality.near_limits(judged, "change", qrule)
    assert len(got) == 2
    assert "prefill (top1) t 3.48 of 3.5" in got[0]
    assert "chunk excludes a KLD loss above 9.60 % (margin 10.00)" in got[1]


def test_a_verdict_of_the_older_reference_says_so_first(tmp_path, monkeypatch, capsys):
    real = quality.judge_candidate

    def judge(name, older):
        def run(a, ctx, *rest, **k):
            ctx.older_ref = older
            _noise_ok(ctx)
            return real(a, ctx, *rest, **k)

        monkeypatch.setattr(quality, "judge_candidate", run)
        monkeypatch.setattr(sys.modules[__name__], "_noise_ok", _allow_twice)
        (tmp_path / name).mkdir()
        return _verdict(tmp_path / name, monkeypatch, capsys, entered=True)[1]

    out = judge("fn", "the exact teacher of fn would need about 131 GB").splitlines()
    assert out[0].startswith("quality ") and out[1].startswith("OLDER REFERENCE")
    assert "BY HAND" not in out[1]
    assert "exact float32" in judge("small", "").splitlines()[1]


def _allow_twice(ctx, ok=True):
    f = quality.noise_file(ctx)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(ok=ok, failed=[])))


def test_a_fail_of_the_older_reference_is_read_by_hand(capsys):
    ctx = quality.Ctx(Path("/m/fn"), "ident", "corpus", None, 1.0)
    a = SimpleNamespace(base="b", cand="c", cand_mode="base")
    for older, hand in (("it would need 131 GB", True), ("", False)):
        ctx.older_ref = older
        quality.report(a, ctx, {}, "FAIL", {}, {}, qrule)
        assert ("READ THIS FAIL BY HAND" in capsys.readouterr().out) is hand


def test_teacher_identity_includes_runtime_and_model_without_importing_teacher(
    monkeypatch,
):
    from yunshu_verify import quality_teacher as qt

    monkeypatch.delenv("MLX_ENABLE_TF32", raising=False)
    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "stack-1")
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    before = qt.root(ctx, "short")
    assert qt.root(ctx, "short") == before
    assert "MLX_ENABLE_TF32" not in __import__("os").environ
    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "stack-2")
    assert qt.root(ctx, "short") != before
    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "stack-1")
    ctx.ident = "another-model"
    assert qt.root(ctx, "short") != before


def test_records_that_were_moved_are_still_known_by_the_job_that_made_them(tmp_path, monkeypatch):  # fmt: skip
    monkeypatch.setattr(quality, "ROOT", tmp_path)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    gq = SimpleNamespace(jobs_dir=jobs)
    arm = tmp_path / "teacher" / "t0"
    arm.mkdir(parents=True)
    marker = arm / "_done.teacher.0of5.json"
    marker.write_text(json.dumps(dict(job="1223-1-x")))
    assert quality.capture_health(gq, [arm.parent])[0]  # no such job
    record = jobs / "1223-1-x.json"
    record.write_text(json.dumps(dict(state="failed", rc=1)))
    assert quality.capture_health(gq, [arm.parent])[0]
    record.write_text(json.dumps(dict(state="done", rc=0)))
    assert quality.capture_health(gq, [arm.parent])[0] == []
    marker.write_text("{}")
    assert quality.capture_health(gq, [arm.parent])[0]


def test_a_declared_secret_is_not_written_to_the_verdict(tmp_path, monkeypatch, capsys):
    from kldcap import qswitches

    original = _spec

    def spec(name, *args, **kwargs):
        got = original(name, *args, **kwargs)
        if name == "cand":
            got.env = {
                "MLX_SOME_TOKEN": "private-credential",
                "YUNSHU_DEFAULT_MAX_TOKENS": "123",
            }
        return got

    monkeypatch.setitem(globals(), "_spec", spec)
    _, out, result = _verdict(tmp_path, monkeypatch, capsys, entered=True)
    assert "private-credential" not in result.read_text()
    assert "private-credential" not in out
    reasons = "\n".join(_stored(result)["reasons"])
    assert "MLX_SOME_TOKEN=<set>" in reasons
    assert "YUNSHU_DEFAULT_MAX_TOKENS=123" in reasons
    env = _stored(result)["cand_env"]
    assert qswitches.matches(
        "MLX_SOME_TOKEN",
        "private-credential",
        env["MLX_SOME_TOKEN"],
        qswitches.salt(quality.ROOT),
    )
    assert env["YUNSHU_DEFAULT_MAX_TOKENS"] == "123"


def test_the_command_finds_its_capture_modules_from_a_bare_path(tmp_path):
    """12-27: ``run`` imported kldcap before scripts/ was on the path; only the test session had it there."""
    import os
    import subprocess
    import sys

    code = (
        "import sys; from types import SimpleNamespace; from yunshu_verify import quality\n"
        "class Reached(Exception): pass\n"
        "def stop(name): raise Reached\n"
        "quality.model_dir = stop\n"
        "assert not any(p.endswith('scripts') for p in sys.path)\n"
        "try: quality.run(SimpleNamespace(model='m'))\n"
        "except Reached: print('reached')\n"
    )
    root = Path(__file__).resolve().parents[2]
    got = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root / "python"), "HOME": str(tmp_path)},
    )
    assert got.stdout.strip() == "reached", got.stderr[-600:]


def test_the_long_cache_path_alone_has_the_reference_of_its_texts(monkeypatch):
    """Its server captures the texts too; without their reference 12 minutes of capture had no verdict."""
    from types import SimpleNamespace

    from yunshu_verify import quality_teacher, quality_texts

    monkeypatch.setattr(quality_teacher, "ensure", lambda ctx, suite: suite)
    ctx, old = SimpleNamespace(older_ref=""), SimpleNamespace(older_ref="too large")
    assert quality_texts.reference(ctx, ("apc", "apclong"), None) == "texts"
    assert quality_texts.reference(ctx, ("apc",), None) is None
    assert quality_texts.reference(old, ("apclong",), None) is None
    assert quality_texts.reference(ctx, (), "had") == "had"


def test_a_capture_whose_record_the_queue_has_archived_is_still_proved(tmp_path):
    """The queue files a record away after a week: on 12-30 every verdict on a reference of 12-23 was refused for it."""
    from types import SimpleNamespace

    from yunshu_verify import quality

    marker = tmp_path / "t0" / "_done.teacher.0of5.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"job": "1223-000000-00-teacher"}))
    archive = tmp_path / "jobs" / "archive"
    archive.mkdir(parents=True)
    gq = SimpleNamespace(jobs_dir=tmp_path / "jobs")
    assert quality._job_of(gq, marker) is None
    record = archive / "1223-000000-00-teacher.json"
    record.write_text(json.dumps({"state": "done", "rc": 0}))
    assert quality._job_of(gq, marker) == {"state": "done", "rc": 0}
    record.write_text(json.dumps({"state": "done", "rc": 1}))
    assert quality._job_of(gq, marker) is None


def test_quality_refuses_diverged_arms_before_any_capture(tmp_path, monkeypatch):
    """A branch pair must be rejected before the first ensure/queue operation."""
    import subprocess

    from yunshu_verify import abrun
    from yunshu_verify.gpuq import InfraError

    def git(*args, input=None):
        return subprocess.run(
            ["git", *args],
            cwd=tmp_path,
            input=input,
            capture_output=True,
            text=True,
            check=True,
            env={
                **__import__("os").environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.org",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.org",
            },
        ).stdout.strip()

    git("init", "-q")
    tree = git("mktree", input="")
    root = git("commit-tree", tree, "-m", "root")
    base_sha = git("commit-tree", tree, "-p", root, "-m", "base branch")
    cand_sha = git("commit-tree", tree, "-p", root, "-m", "candidate branch")
    monkeypatch.setattr(abrun, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(quality, "model_dir", lambda *_: tmp_path)
    monkeypatch.setattr(quality.abkld, "applicable", lambda *a: None)
    monkeypatch.setattr(quality.abkld, "checkpoint_identity", lambda *_: "ident")
    monkeypatch.setattr(quality, "Gpuq", lambda: None)
    monkeypatch.setattr(
        quality,
        "resolve_arm",
        lambda name, *a, **kw: abrun.Arm(
            name, name, base_sha if name == "base" else cand_sha, tmp_path, ""
        ),
    )

    def forbidden(*a, **kw):
        pytest.fail("capture/teacher work ran before ancestor check")

    monkeypatch.setattr(quality, "ensure", forbidden)
    monkeypatch.setattr(quality.quality_teacher, "ensure", forbidden)
    args = SimpleNamespace(
        model="x",
        mem_gb=1,
        priority=-3,
        timeout=1,
        base="base",
        cand="cand",
        calibrate=False,
        controls=False,
        cand_mode="base",
        cand_env=[],
    )
    with pytest.raises(InfraError, match="not an ancestor"):
        quality.run(args)
