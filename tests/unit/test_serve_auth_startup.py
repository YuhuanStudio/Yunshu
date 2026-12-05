"""`yunshu serve` auth startup helpers: --auth-token auto and weak/missing credential warnings."""

from yunshu_cli.serve import (
    auth_startup_warnings,
    expand_auto_token,
    exposed_without_auth,
)


def test_auto_token_is_random_and_long():
    a, gen_a = expand_auto_token("auto")
    b, _ = expand_auto_token("AUTO")
    assert gen_a and a and b and a != b
    assert len(a) >= 32


def test_explicit_or_missing_token_is_untouched():
    assert expand_auto_token("s3cret-value-1234") == ("s3cret-value-1234", False)
    assert expand_auto_token(None) == (None, False)


def test_short_token_warns():
    w = auth_startup_warnings("127.0.0.1", "short")
    assert len(w) == 1 and "5 characters" in w[0]
    assert auth_startup_warnings("127.0.0.1", "x" * 16) == []


def test_non_loopback_without_any_auth_is_exposed():
    assert exposed_without_auth("0.0.0.0", None, False)
    assert exposed_without_auth("0.0.0.0", "x" * 16, False, auth_disabled=True)
    assert not exposed_without_auth("127.0.0.1", None, False)
    assert not exposed_without_auth("::1", None, False)


def test_a_token_or_managed_keys_count_as_auth():
    assert not exposed_without_auth("0.0.0.0", "x" * 16, False)
    assert not exposed_without_auth("0.0.0.0", None, True)


def test_serve_refuses_an_open_network_bind_unless_allowed(monkeypatch):
    # S1: --host 0.0.0.0 with no token and no keys used to start with a warning.
    import importlib

    from typer.testing import CliRunner

    from yunshu_cli import app
    from yunshu_engine import settings

    serve_module = importlib.import_module("yunshu_cli.serve")
    settings.clear_overrides()
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    from yunshu_gateway.security import key_store

    monkeypatch.setattr(key_store.get_store(), "has_keys", lambda: False)
    reached = []
    monkeypatch.setattr(
        serve_module,
        "_check_bind_address",
        lambda *a: reached.append(a) or (_ for _ in ()).throw(OSError("stop")),
    )
    try:
        r = CliRunner().invoke(
            app, ["serve", "--model", "/m", "--host", "0.0.0.0", "--port", "0"]
        )
        assert (
            r.exit_code == 2
            and "without authentication" in r.output
            and "--allow-unauthenticated" in r.output
        )
        assert reached == []
        r = CliRunner().invoke(
            app,
            [
                "serve",
                "--model",
                "/m",
                "--host",
                "0.0.0.0",
                "--port",
                "0",
                "--allow-unauthenticated",
            ],
        )
        assert reached, r.output  # went on to the bind check
    finally:
        settings.clear_overrides()
