import importlib.util
import sys
from pathlib import Path

RES = Path(__file__).parents[2] / "scripts/research"
sys.path.insert(0, str(RES))
spec = importlib.util.spec_from_file_location("recover_probe", RES / "recover_probe.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


def test_judge_fails_closed():
    ok = rp.judge(0, "RECOVER x engaged\n", (r"engaged",))
    assert ok["pass"]
    assert not rp.judge(1, "engaged", (r"engaged",))["pass"]
    assert not rp.judge(0, "", (r"engaged",))["pass"]
    assert not rp.judge(0, "fine", (r"engaged",))["pass"]  # not engaged
    assert not rp.judge(0, "Traceback (most recent call last)\nengaged", (r"engaged",))[
        "pass"
    ]


def test_registry_is_valid_and_backlog_is_well_formed():
    probes = rp.all_probes()
    assert probes
    assert rp.validate(probes) == []
    for p in probes:
        e = rp.backlog_entry(p)
        assert e["argv"][:4] == ["scripts/dev/gpuq", "run", "--priority", "-1"]
        assert "--mem-gb" in e["argv"] and e["key"] == f"recover-{p.key}"


def test_validate_rejects_a_probe_without_engagement_or_script():
    from recover_probes import Probe

    bad = rp.validate(
        [Probe("x", ("r",), 1, 1, ("python", "scripts/research/nope.py"), ())]
    )
    assert any("engagement" in b for b in bad) and any("not found" in b for b in bad)
