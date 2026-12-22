"""The expiry setting says everything it deletes: batch results go with the files."""

from __future__ import annotations

from yunshu_engine import settings


def test_the_ttl_setting_names_batch_results():
    text = settings.REGISTRY["YUNSHU_FILES_TTL_DAYS"].description
    assert "batches" in text and "results" in text and "keep forever" in text
