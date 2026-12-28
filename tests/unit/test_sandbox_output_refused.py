"""A code-execution output file the Files store refuses (disk free-space reserve) is reported, counted and never silent."""

from __future__ import annotations

import pytest

from yunshu_engine import fallbacks
from yunshu_gateway import files_store
from yunshu_gateway.files_store import FileStore, StoreFullError
from yunshu_gateway.sandbox import files as cfiles
from yunshu_gateway.sandbox.containers import ContainerManager
from yunshu_gateway.sandbox.executor import CodeExecutor
from yunshu_gateway.sandbox.result import ExecResult, model_text, note_refused

MIB = 1 << 20


@pytest.fixture
def reserve_forced_on(tmp_path, monkeypatch):
    """The unit-test default neutralises the reserve check; here the real refusal runs with 7 MiB missing."""
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    files_store.reset_store()
    monkeypatch.setattr(FileStore, "_below_reserve", lambda self, incoming: True)
    monkeypatch.setattr(FileStore, "_reserve_shortfall", lambda self, incoming: 7 * MIB)
    yield
    files_store.reset_store()


def test_capture_returns_the_refused_file_with_name_size_reason_and_space_needed(
    reserve_forced_on, tmp_path
):
    c = ContainerManager(tmp_path / "boxes", 60).create()
    (cfiles.make_output_dir(c, "call") / "r.csv").write_bytes(b"data\n")
    ex = CodeExecutor.__new__(CodeExecutor)
    stored, refused = ex._capture(c, "call")
    assert stored == []
    assert refused == [
        {
            "filename": "r.csv",
            "bytes": 5,
            "reason": "disk free-space reserve",
            "needed_bytes": 7 * MIB,
        }
    ]


def test_the_result_the_model_and_client_read_names_the_unsaved_file_and_it_is_counted(
    reserve_forced_on,
):
    before = (fallbacks.counts().get("code_exec_output_refused") or {}).get("count", 0)
    res = ExecResult(stdout="done\n")
    note_refused(
        res,
        [
            {
                "filename": "r.csv",
                "bytes": 5,
                "reason": "disk free-space reserve",
                "needed_bytes": 7 * MIB,
            }
        ],
    )
    assert (
        "r.csv" in res.stderr
        and "was NOT saved: disk free-space reserve" in res.stderr
        and "7 MiB more free space needed" in res.stderr
    )
    assert "r.csv" in model_text(res) and res.refused[0]["bytes"] == 5
    assert fallbacks.counts()["code_exec_output_refused"]["count"] == before + 1


def test_a_files_api_upload_is_507_not_500(reserve_forced_on):
    store = files_store.get_store()
    with pytest.raises(StoreFullError) as ei:
        store.put(b"x", "a.txt", "assistants")
    assert (
        ei.value.status == 507
        and ei.value.code == "insufficient_storage"
        and ei.value.needed_bytes == 7 * MIB
    )


def test_a_batch_whose_result_file_is_refused_keeps_its_answers_and_stays_finalizing(
    reserve_forced_on,
):
    from yunshu_gateway.routers.batches import BatchJobRunner

    store = files_store.get_store()
    rec = {
        "id": "batch_" + "b" * 24,
        "api": "openai",
        "counts": {"succeeded": 1, "errored": 0, "canceled": 0, "expired": 0},
    }
    store.save_batch(rec)
    store.append_line(rec["id"], "out", {"custom_id": "1"})
    with pytest.raises(StoreFullError):  # the runner writes the reason and tries again
        BatchJobRunner._finalize(None, store, rec, [], "completed")
    kept = store.load_batch(rec["id"])
    assert kept["status"] == "finalizing" and "output_file_id" not in kept
    assert [ln["custom_id"] for ln in store.read_lines(rec["id"], "out")] == ["1"]
