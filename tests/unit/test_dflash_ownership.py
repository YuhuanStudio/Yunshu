"""MODM audit C9: one DFlash implementation. The DFlash batch, ring and tree live under arch/qwen35 and are qwen35-owned; Flash-Next's DFlash row
class subclasses that batch and adds only its own chain verify. No second DFlash batch class exists under arch/."""

import ast
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def _classes(path: Path) -> dict[str, list[str]]:
    tree = ast.parse(path.read_text())
    return {
        n.name: [ast.unparse(b) for b in n.bases]
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef)
    }


def test_flashnext_dflash_subclasses_the_qwen35_batch():
    assert _classes(ENGINE / "arch/qwen4/flashnext_dflash.py")["FlashNextDFlash"] == [
        "DFlashBatch"
    ]
    assert "DFlashBatch" in _classes(ENGINE / "arch/qwen35/dflash.py")


def test_no_second_dflash_batch_class_exists():
    found = [
        str(f.relative_to(ENGINE))
        for f in (ENGINE / "arch").rglob("*.py")
        if "DFlashBatch" in _classes(f) and f.name != "dflash.py"
    ]
    assert not found, f"a second DFlashBatch class: {found}"
