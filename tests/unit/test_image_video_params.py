"""Two image/video generation API-contract consistency fixes.
(1) /v1/images/variations + /edits accepted response_format="url" but always returned
    b64_json only (the other 4 image endpoints honor url).
(2) /v1/video/generations rejected a data-URL-prefixed base64 image that every image
    endpoint accepts (it now reuses _decode_image_b64)."""

from __future__ import annotations

from yunshu_gateway.routers.images import _decode_image_b64


def test_decode_image_b64_strips_data_uri():
    assert _decode_image_b64("data:image/png;base64,QUJD") == b"ABC"
    assert _decode_image_b64("QUJD") == b"ABC"  # raw still works
