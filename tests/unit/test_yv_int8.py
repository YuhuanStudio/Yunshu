import importlib.machinery
import importlib.util
from pathlib import Path

P = Path(__file__).resolve().parents[2] / "scripts" / "dev" / "yv-int8"


def load():
    loader = importlib.machinery.SourceFileLoader("yv_int8", str(P))
    spec = importlib.util.spec_from_loader("yv_int8", loader)
    m = importlib.util.module_from_spec(spec)
    loader.exec_module(m)
    return m


def test_int8_ab_sets_the_precision_and_fails_closed_on_engagement():
    cmd = load().build(["--base", "a", "--cand", "b", "--model", "m", "--label", "l"])
    assert cmd[1] == "ab"
    assert ["--env", "YUNSHU_KV_PRECISION=int8"] == cmd[2:4]
    assert ["--engaged", "log:KV precision: int8"] == cmd[4:6]
    assert cmd[cmd.index("--suite") + 1] == "identity,speed"


def test_an_explicit_suite_is_kept():
    cmd = load().build(["--suite", "identity", "--base", "a"])
    assert cmd.count("--suite") == 1 and cmd[cmd.index("--suite") + 1] == "identity"
