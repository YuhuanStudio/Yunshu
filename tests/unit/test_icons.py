from yunshu_gateway.routers.yunshu import icons


def test_names():
    assert icons.valid_name("hf", "Qwen")
    assert not icons.valid_name("hf", "../etc")
    assert not icons.valid_name("hf", "..")
    assert icons.valid_name("site", "example.org")
    for name in ("localhost", "127.0.0.1", "example.org:443", "a/b"):
        assert not icons.valid_name("site", name)


def test_cache_and_disabled(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        icons, "_lookup", lambda *args: calls.append(args) or (b"image", "image/png")
    )
    assert icons.resolve("hf", "Qwen", tmp_path, False) is None
    assert icons.resolve("hf", "Qwen", tmp_path, True) == (b"image", "image/png")
    assert icons.resolve("hf", "Qwen", tmp_path, False) == (b"image", "image/png")
    assert len(calls) == 1


def test_negative_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(icons, "_lookup", lambda *args: calls.append(args))
    assert icons.resolve("hf", "missing", tmp_path, True) is None
    assert icons.resolve("hf", "missing", tmp_path, True) is None
    assert len(calls) == 1
    monkeypatch.setattr(icons.time, "time", lambda: 9999999999)
    icons.resolve("hf", "missing", tmp_path, True)
    assert len(calls) == 2


def test_lookup_rejects_non_image_and_large(monkeypatch):
    monkeypatch.setattr(icons, "_get", lambda *_: (b"html", "text/html"))
    assert icons._lookup("site", "example.org") is None

    def too_large(*_):
        raise ValueError("response too large")

    monkeypatch.setattr(icons, "_get", too_large)
    assert icons._lookup("site", "example.org") is None


def test_site_icon_comes_from_the_home_page_link_when_favicon_ico_is_missing(
    monkeypatch,
):
    html = (
        b'<html><head><link rel="stylesheet" href="/a.css">'
        b'<link rel="shortcut icon" href="/static/f.ico"></head></html>'
    )
    seen = []

    def fake_get(url, limit):
        seen.append(url)
        if url == "https://example.org/favicon.ico":
            raise ValueError("upstream error")
        if url == "https://example.org/":
            return html, "text/html"
        if url == "https://example.org/static/f.ico":
            return b"icon", "image/x-icon"
        raise AssertionError(url)

    monkeypatch.setattr(icons, "_get", fake_get)
    assert icons._lookup("site", "example.org") == (b"icon", "image/x-icon")
    assert seen == [
        "https://example.org/favicon.ico",
        "https://example.org/",
        "https://example.org/static/f.ico",
    ]


def test_page_icon_links_stay_on_https_and_are_few(monkeypatch):
    html = (
        b'<link rel="icon" href="http://example.org/plain.png">'
        b"<link rel='icon' href='//cdn.example.org/a.png'>"
    )
    monkeypatch.setattr(icons, "_get", lambda *_: (html, "text/html"))
    assert icons._page_icon_urls("example.org") == ["https://cdn.example.org/a.png"]
