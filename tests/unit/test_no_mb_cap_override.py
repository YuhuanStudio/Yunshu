from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def test_nothing_in_arch_or_kernels_sets_the_mb_cap():
    hits = [
        str(p)
        for d in ("arch", "kernels")
        for p in (ROOT / d).rglob("*.py")
        if "MLX_MAX_MB_PER_BUFFER" in p.read_text()
    ]
    assert hits == [], (
        "MLX main holds command-buffer temporaries up to this cap; keep the stock 50 MB"
    )
