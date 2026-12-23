import io
from unittest.mock import patch

from scripts.dev import doc_live_check


def test_get_marks_health_probes_internal():
    class Response(io.BytesIO):
        status = 200

    with patch.object(
        doc_live_check.urllib.request, "urlopen", return_value=Response(b"ok")
    ) as open_url:
        assert doc_live_check.get("/health/ready") == (200, "ok")
    request = open_url.call_args.args[0]
    assert request.get_header("X-yunshu-internal") == "1"
