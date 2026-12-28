"""A wiring-only fullcmp cell (engine starts, engaged-mode line shows) bypasses the quiet-machine gates, is marked wiring_only, and is rejected by the
audit and the results store, so it can never be a timing result (lead 11-24: our own agents (node) hold the CPU; the timed batch runs only when they are idle)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tests.support.harness_path import use_harness

ROOT = Path(__file__).resolve().parents[2]
use_harness()
sys.path.insert(0, str(ROOT / "python"))

import fullcmp_audit as fa  # noqa: E402
import fullcmp_run as fr  # noqa: E402

from tests.support.fullcmp_audit_support import _fake_run, _qcell  # noqa: E402
from tests.support.verify_fullcmp_store_support import raw, two_engines  # noqa: E402
from yunshu_verify.store import ResultStore, fullcmp  # noqa: E402


def test_the_job_body_has_no_quiet_gate_only_when_wiring_only(monkeypatch):
    cells = [
        {
            "engine": "tf-1.3.4",
            "id": "B1.core.tf-1.3.4.1K.c1.code.o512.single.th-off.none.greedy",
        }
    ]
    monkeypatch.setattr(
        fr,
        "cell_command",
        lambda c, rep, pin, label, profile=False: ["tfbench", c["id"]],
    )
    monkeypatch.setattr(
        fr, "raw_path", lambda e, i, rep: Path("/raw") / e / f"{i}.jsonl"
    )
    monkeypatch.setattr(fr, "WIRING_ONLY", False)
    assert "gate" in fr.job_script(cells, 0, {}, "lab")
    monkeypatch.setattr(fr, "WIRING_ONLY", True)
    assert "gate" not in fr.job_script(cells, 0, {}, "lab")


def test_the_cell_env_carries_the_wiring_flag_only_when_asked(monkeypatch):
    pin = {
        "python_executable": "/py",
        "launch": {
            "harness_env": {
                "TFB_YUNSHU_BIN": "b",
                "TFB_YUNSHU_SRC": "s",
                "PYTHONPATH": "p",
            }
        },
    }
    monkeypatch.setattr(fr, "WIRING_ONLY", False)
    assert "TFB_WIRING_ONLY=1" not in fr.cell_env("yunshu", pin, label="l")
    monkeypatch.setattr(fr, "WIRING_ONLY", True)
    assert "TFB_WIRING_ONLY=1" in fr.cell_env("yunshu", pin, label="l")


def test_wiring_only_needs_its_own_raw_root(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(fr, "PIN_PATH", tmp_path / "no-installation-pin.json")
    rc = fr.main(
        ["--batch", "B1", "--manifest", str(tmp_path / "m.jsonl"), "--wiring-only"]
    )
    assert rc == 2 and "--raw-root" in capsys.readouterr().err
    fr.WIRING_ONLY = False


def test_the_audit_refuses_a_wiring_only_cell_even_with_clean_quiet_snapshots():
    from tests.support.fullcmp_audit_support import quiet_record  # noqa: E402

    cf = _qcell("c1", 0, quiet_record(0.5), quiet_record(0.5))
    assert fa.check_quiet_machine(_fake_run([cf])).violations == []
    cf.header["wiring_only"] = True
    res = fa.check_quiet_machine(_fake_run([cf]))
    assert len(res.violations) == 1 and "wiring_only" in res.violations[0]


def test_the_store_never_ingests_a_wiring_only_file(tmp_path):
    two_engines(tmp_path)
    raw(tmp_path, "tf-1.3.4", "1.3.4", 0, 9999.0)
    f = next((tmp_path / "tf-1.3.4").glob("*.jsonl"))
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[0]["wiring_only"] = True
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = ResultStore(tmp_path / "store")
    c = fullcmp.ingest_root(st.db, tmp_path, gpuq_dir=tmp_path / "gq")
    assert c["wiring_only"] == 1 and c["files"] == 9 and c["incomplete"] == 0
    assert st.db.execute(
        "select count(*) from fullcmp_samples where engine='tf-1.3.4'"
    ).fetchone() == (0,)


# ---- direction-only: the gate is recorded, not enforced; the cell is never a result ----


def test_direction_only_keeps_the_gate_in_the_job_but_records(monkeypatch):
    cells = [
        {
            "engine": "tf-1.3.4",
            "id": "B1.core.tf-1.3.4.1K.c1.code.o512.single.th-off.none.greedy",
        }
    ]
    monkeypatch.setattr(
        fr,
        "cell_command",
        lambda c, rep, pin, label, profile=False: ["tfbench", c["id"]],
    )
    monkeypatch.setattr(
        fr, "raw_path", lambda e, i, rep: Path("/raw") / e / f"{i}.jsonl"
    )
    monkeypatch.setattr(fr, "WIRING_ONLY", False)
    monkeypatch.setattr(fr, "DIRECTION_ONLY", False)
    assert "--record-only" not in fr.job_script(cells, 0, {}, "lab")
    monkeypatch.setattr(fr, "DIRECTION_ONLY", True)
    body = fr.job_script(cells, 0, {}, "lab")
    assert "gate" in body and "--record-only" in body


def test_the_cell_env_carries_the_direction_flag_only_when_asked(monkeypatch):
    pin = {
        "python_executable": "/py",
        "launch": {
            "harness_env": {
                "TFB_YUNSHU_BIN": "b",
                "TFB_YUNSHU_SRC": "s",
                "PYTHONPATH": "p",
            }
        },
    }
    monkeypatch.setattr(fr, "DIRECTION_ONLY", False)
    assert "TFB_DIRECTION_ONLY=1" not in fr.cell_env("yunshu", pin, label="l")
    monkeypatch.setattr(fr, "DIRECTION_ONLY", True)
    assert "TFB_DIRECTION_ONLY=1" in fr.cell_env("yunshu", pin, label="l")


def test_direction_only_needs_its_own_raw_root_and_excludes_wiring_only(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.setattr(fr, "PIN_PATH", tmp_path / "no-installation-pin.json")
    m = str(tmp_path / "m.jsonl")
    rc = fr.main(["--batch", "B1", "--manifest", m, "--direction-only"])
    assert rc == 2 and "--raw-root" in capsys.readouterr().err
    rc = fr.main(
        [
            "--batch",
            "B1",
            "--manifest",
            m,
            "--direction-only",
            "--wiring-only",
            "--raw-root",
            str(tmp_path / "raw"),
        ]
    )
    assert rc == 2 and "excludes --wiring-only" in capsys.readouterr().err
    fr.DIRECTION_ONLY = False
    fr.WIRING_ONLY = False


def test_the_audit_refuses_a_direction_only_cell_even_with_clean_quiet_snapshots():
    from tests.support.fullcmp_audit_support import quiet_record  # noqa: E402

    cf = _qcell("c1", 0, quiet_record(0.5), quiet_record(0.5))
    assert fa.check_quiet_machine(_fake_run([cf])).violations == []
    cf.header["direction_only"] = True
    res = fa.check_quiet_machine(_fake_run([cf]))
    assert len(res.violations) == 1 and "direction_only" in res.violations[0]


def test_the_store_never_ingests_a_direction_only_file(tmp_path):
    two_engines(tmp_path)
    raw(tmp_path, "tf-1.3.4", "1.3.4", 0, 9999.0)
    f = next((tmp_path / "tf-1.3.4").glob("*.jsonl"))
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[0]["direction_only"] = True
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = ResultStore(tmp_path / "store")
    c = fullcmp.ingest_root(st.db, tmp_path, gpuq_dir=tmp_path / "gq")
    assert c["direction_only"] == 1 and c["files"] == 9 and c["incomplete"] == 0
    assert st.db.execute(
        "select count(*) from fullcmp_samples where engine='tf-1.3.4'"
    ).fetchone() == (0,)


def test_tfbench_waives_the_host_gates_for_wiring_and_direction_runs_only(monkeypatch):
    import tfbench  # noqa: E402

    for var in ("TFB_WIRING_ONLY", "TFB_DIRECTION_ONLY"):
        monkeypatch.delenv(var, raising=False)
    assert not tfbench.gates_waived() and not tfbench.direction_only()
    monkeypatch.setenv("TFB_DIRECTION_ONLY", "1")
    assert tfbench.direction_only() and tfbench.gates_waived()
    assert not tfbench.wiring_only()
    monkeypatch.delenv("TFB_DIRECTION_ONLY")
    monkeypatch.setenv("TFB_WIRING_ONLY", "1")
    assert tfbench.gates_waived() and not tfbench.direction_only()
