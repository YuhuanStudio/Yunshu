"""A catalog entry whose checkpoint ships a vision tower carries the `vision` trait, so the `!vision` refusal cells skip it."""

from yunshu_verify.sources.models import load_catalog


def test_gemma4_e4b_serves_images():
    row = next(r for r in load_catalog() if r["id"] == "gemma-4-e4b-it-bf16")
    assert "vision" in row["traits"]
