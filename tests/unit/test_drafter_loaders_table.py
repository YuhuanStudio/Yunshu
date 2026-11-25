"""The round driver finds drafter loaders and checkpoint heads through the formats table, never by name."""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("mlx_vlm")

from yunshu_engine.arch import formats  # noqa: E402
from yunshu_engine.round_driver import draftlm  # noqa: E402


def test_the_table_names_the_loaders_in_the_old_order() -> None:
    table = formats.table("drafter_loaders")
    assert table["assistant"] == (
        "yunshu_engine.arch.gemma.assistant",
        "load_assistant",
    )
    # DSpark was tried before the MTP head (the old if / elif order); the generic MTP head follows in draftlm
    assert table["checkpoint_heads"] == ("yunshu_engine.arch.deepseek.dspark",)


def test_every_table_entry_resolves_to_the_functions_the_driver_calls() -> None:
    table = formats.table("drafter_loaders")
    module, name = table["assistant"]
    assert callable(getattr(importlib.import_module(module), name))
    for module in table["checkpoint_heads"]:
        mod = importlib.import_module(module)
        assert callable(mod.detect) and callable(mod.load_head)


def test_each_head_makes_its_own_drafter_class(monkeypatch) -> None:
    from yunshu_engine.arch.deepseek import dspark
    from yunshu_engine.round_driver import dflash_row, mtp_head

    for module, head_name, drafter_name in (
        (dflash_row, "DFlashHead", "DFlashDrafter"),
        (dspark, "DSparkHead", "DSparkDrafter"),
        (mtp_head, "MtpHead", "MtpDrafter"),
    ):
        monkeypatch.setattr(
            module, drafter_name, lambda head, n=drafter_name: (n, head)
        )
        head = object.__new__(getattr(module, head_name))
        assert draftlm.RowDrafters(head=head).make() == (drafter_name, head)


def test_the_assistant_handle_makes_the_assistant_drafter() -> None:
    from yunshu_engine.arch.gemma.assistant import AssistantDrafter, AssistantHandle

    proposer = object()
    got = draftlm.RowDrafters(assistant=AssistantHandle(proposer)).make()
    assert type(got) is AssistantDrafter and got.assistant is proposer


def test_draftlm_names_no_family() -> None:
    # source-scan: structure guard, the drafter loader module stays family-free (names live in the loader table)
    import inspect

    src = inspect.getsource(draftlm.build_row_drafters) + inspect.getsource(
        draftlm.RowDrafters
    )
    for stem in ("gemma", "dspark", "deepseek", "Assistant"):
        assert stem not in src, stem


def _stub_heads(monkeypatch, dspark_found: bool, mtp_found: bool) -> list:
    from yunshu_engine.arch.deepseek import dspark
    from yunshu_engine.round_driver import mtp_head

    calls: list = []
    monkeypatch.setattr(dspark, "detect", lambda path: {} if dspark_found else None)
    monkeypatch.setattr(mtp_head, "detect", lambda path: {} if mtp_found else None)
    monkeypatch.setattr(dspark, "load_head", lambda *a: calls.append("dspark") or "D")
    monkeypatch.setattr(mtp_head, "load_head", lambda *a: calls.append("mtp") or "M")
    return calls


def test_a_checkpoint_with_both_heads_loads_the_family_head_first(monkeypatch) -> None:
    calls = _stub_heads(monkeypatch, True, True)
    got = draftlm.build_row_drafters(
        object(), "x", None, None, checkpoint_head=True, mtp_head=object()
    )
    assert calls == ["dspark"] and got.head == "D"


def test_a_checkpoint_with_only_the_mtp_head_loads_it(monkeypatch) -> None:
    calls = _stub_heads(monkeypatch, False, True)
    got = draftlm.build_row_drafters(
        object(), "x", None, None, checkpoint_head=True, mtp_head=object()
    )
    assert calls == ["mtp"] and got.head == "M"


def test_a_checkpoint_with_no_head_loads_none(monkeypatch) -> None:
    calls = _stub_heads(monkeypatch, False, False)
    assert (
        draftlm.build_row_drafters(
            object(), "x", None, None, checkpoint_head=True, mtp_head=None
        )
        is None
    )
    assert calls == []
