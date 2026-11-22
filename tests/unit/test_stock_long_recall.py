import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location(
    "stock_long_recall",
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts/research/stock_long_recall.py",
)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def test_expected_matches_the_ledger_rule():
    prompt, shelf = m.build_prompt(300)
    assert (
        shelf == 200
        and f"shelf {shelf} holds ledger volume {m.expected_volume(shelf)}." in prompt
    )


def test_first_line_number():
    assert m.first_line_number("18105\n1\n2") == 18105
    assert m.first_line_number("Volume 3") is None


def test_size_to_budget_converges_on_a_linear_counter():
    prompt, count, shelf = m.size_to_budget(lambda p: len(p) // 4, 20000)
    assert 19400 <= count <= 20000 and shelf >= 1
