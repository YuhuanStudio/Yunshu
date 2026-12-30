from yunshu_gateway import public_fetch


def test_get_enforces_size_and_rejects_unsafe_redirects(monkeypatch):
    import pytest

    class Raw:
        def close(self):
            pass

    class Response:
        status = 200

        def getheader(self, name):
            return "image/png" if name == "Content-Type" else None

        def read(self, limit):
            return b"x" * limit

    class Connection:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            return Response()

        def close(self):
            pass

    class Context:
        def wrap_socket(self, raw, **kwargs):
            return raw

    monkeypatch.setattr(
        public_fetch.socket,
        "getaddrinfo",
        lambda *a, **k: [(0, 0, 0, "", ("8.8.8.8", 443))],
    )
    monkeypatch.setattr(public_fetch.socket, "create_connection", lambda *a, **k: Raw())
    monkeypatch.setattr(public_fetch.ssl, "create_default_context", lambda: Context())
    monkeypatch.setattr(public_fetch.http.client, "HTTPSConnection", Connection)
    with pytest.raises(ValueError, match="too large"):
        public_fetch.get("https://example.org/favicon.ico", 10)
    Response.status = 302
    Response.getheader = lambda self, name: (
        "http://example.org/icon" if name == "Location" else None
    )
    with pytest.raises(ValueError, match="unsafe URL"):
        public_fetch.get("https://example.org/favicon.ico", 10)
    monkeypatch.setattr(
        public_fetch.socket,
        "getaddrinfo",
        lambda *a, **k: [(0, 0, 0, "", ("127.0.0.1", 443))],
    )
    with pytest.raises(ValueError, match="non-public"):
        public_fetch.get("https://example.org/favicon.ico", 10)
