"""The console's HTTPS side: a certificate made on this Mac, good for the home network and nothing else."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from yunshu_console import cli, https

pytestmark = pytest.mark.skipif(
    not Path(https._OPENSSL).exists(), reason="needs macOS's openssl"
)


def _verify(ca: Path, cert: Path) -> str:
    done = subprocess.run(
        [https._OPENSSL, "verify", "-CAfile", str(ca), str(cert)],
        capture_output=True,
        text=True,
    )
    return done.stdout + done.stderr


def test_the_certificate_is_kept_until_the_names_change_or_it_runs_out(tmp_path):
    names, addresses = ["localhost", "mac.local"], ["127.0.0.1", "192.168.1.5"]
    cert, key, ca = https.certificate(tmp_path / "h", names, addresses, now=1000.0)
    assert ": OK" in _verify(ca, cert)
    assert key.stat().st_mode & 0o077 == 0
    assert (ca.parent / "authority.key").stat().st_mode & 0o077 == 0
    first, authority = cert.read_bytes(), ca.read_bytes()
    https.certificate(tmp_path / "h", names, addresses, now=2000.0)
    assert cert.read_bytes() == first
    https.certificate(tmp_path / "h", names, ["127.0.0.1", "192.168.1.9"], now=2000.0)
    second = cert.read_bytes()
    assert second != first
    https.certificate(
        tmp_path / "h", names, ["127.0.0.1", "192.168.1.9"], now=1000.0 + 380 * 86400
    )
    assert cert.read_bytes() != second
    # a device that trusted it once needs no second visit
    assert ca.read_bytes() == authority


def test_the_authority_can_sign_nothing_outside_the_home_network(tmp_path):
    cert, _key, ca = https.certificate(tmp_path / "h", ["bank.example.com"], [])
    assert "permitted subtree violation" in _verify(ca, cert)


def test_only_a_console_beyond_this_mac_answers_in_https(monkeypatch):
    monkeypatch.setattr(cli, "port_busy", lambda host, port: port == 7001)
    assert cli.https_port(None, "127.0.0.1", 8100) is None
    assert cli.https_port(None, "0.0.0.0", 8100) == 8101
    assert cli.https_port(0, "0.0.0.0", 8100) is None
    assert cli.https_port(9443, "127.0.0.1", 8100) == 9443
    assert (
        cli.https_port(None, "0.0.0.0", 7000) is None
    )  # taken: said, and HTTP goes on
    monkeypatch.setenv("YUNSHU_CONSOLE_HTTPS_PORT", "9000")
    assert cli.https_port(None, "127.0.0.1", 8100) == 9000
    monkeypatch.setenv("YUNSHU_CONSOLE_HTTPS_PORT", "0")
    assert cli.https_port(None, "0.0.0.0", 8100) is None


def test_without_openssl_the_console_goes_on(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(https, "_OPENSSL", str(tmp_path / "none"))
    assert https.prepare(tmp_path) is None and "no HTTPS" in caplog.text


def test_both_entrances_of_the_console_hand_over_the_same_arguments(monkeypatch):
    """`yunshu console` crashed on an argument that only `python -m yunshu_console` had (12-31)."""
    from typer.testing import CliRunner

    from yunshu_cli import app

    got = []
    monkeypatch.setattr(cli, "run", got.append)
    monkeypatch.setattr(cli, "port_busy", lambda host, port: False)
    done = CliRunner().invoke(app, ["console", "--https-port", "9443"])
    assert done.exit_code == 0, done.output
    [args] = got
    assert args.https_port == 9443
    assert vars(args).keys() == vars(cli.parser().parse_args([])).keys()


def test_private_key_is_private_during_creation_even_if_it_already_exists(
    tmp_path, monkeypatch
):
    key = tmp_path / "key"
    key.write_text("old key")
    key.chmod(0o644)
    modes = []
    monkeypatch.setattr(
        https, "_openssl", lambda *a, **k: modes.append(key.stat().st_mode & 0o077)
    )
    https._key(key)
    assert modes == [0]


def test_two_consoles_do_not_create_the_authority_at_once(tmp_path, monkeypatch):
    import concurrent.futures
    import threading

    first_inside, release, second_inside = (threading.Event() for _ in range(3))
    original = https._key
    entered = 0
    guard = threading.Lock()

    def key(path):
        nonlocal entered
        if path.name == "authority.key":
            with guard:
                entered += 1
                number = entered
            if number == 1:
                first_inside.set()
                assert release.wait(5)
            else:
                second_inside.set()
        original(path)

    monkeypatch.setattr(https, "_key", key)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        first = pool.submit(https.prepare, tmp_path)
        assert first_inside.wait(5)
        second = pool.submit(https.prepare, tmp_path)
        try:
            assert not second_inside.wait(0.2), (
                "two writers can replace the trusted authority"
            )
        finally:
            release.set()
        for future in (first, second):
            made = future.result(timeout=10)
            assert made is not None
            cert, key_path, ca = made
            import ssl

            ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key_path)
            assert ": OK" in _verify(ca, cert)


def test_failed_authority_creation_can_be_retried(tmp_path, monkeypatch):
    original = https._openssl
    failed = False

    def openssl(*args, cwd):
        nonlocal failed
        if not failed and args[0] == "req" and "-x509" in args:
            failed = True
            Path(args[args.index("-out") + 1]).write_bytes(b"partial certificate")
            raise OSError("disk full")
        return original(*args, cwd=cwd)

    monkeypatch.setattr(https, "_openssl", openssl)
    assert https.prepare(tmp_path) is None
    made = https.prepare(tmp_path)
    assert made is not None
    cert, _, ca = made
    assert ": OK" in _verify(ca, cert)


def test_leaf_renewal_never_exposes_a_mismatched_key_pair(tmp_path, monkeypatch):
    import ssl

    folder = tmp_path / "h"
    cert, key, ca = https.certificate(folder, ["localhost"], ["127.0.0.1"])
    previous = key.read_bytes()
    original = https.os.replace
    checks = []

    def replace(src, dst):
        original(src, dst)
        if Path(dst) in (key, cert):
            ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key)
            checks.append(Path(dst))

    monkeypatch.setattr(https.os, "replace", replace)
    https.certificate(folder, ["localhost", "other.local"], ["127.0.0.1"])
    assert checks and key.read_bytes() == previous
    assert ": OK" in _verify(ca, cert)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["address", "renewal"])
async def test_running_tls_context_refreshes_without_restarting(
    tmp_path, monkeypatch, change
):
    import asyncio
    import ssl

    names = ["localhost"]
    clock = [1000.0]
    monkeypatch.setattr(https, "names_of_this_mac", lambda: (names, ["127.0.0.1"]))
    monkeypatch.setattr(https.time, "time", lambda: clock[0])
    cert, key, _ = https.prepare(tmp_path)
    before = cert.read_bytes()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    if change == "address":
        names.append("new.local")
    else:
        clock[0] += 380 * 86400
    loaded = asyncio.Event()
    loop = asyncio.get_running_loop()

    class Context:
        def load_cert_chain(self, *args):
            context.load_cert_chain(*args)
            loop.call_soon_threadsafe(loaded.set)

    worker = asyncio.create_task(https.renew(Context(), tmp_path, interval=0.01))
    try:
        await asyncio.wait_for(loaded.wait(), 3)
        assert cert.read_bytes() != before
    finally:
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker


def test_a_cached_leaf_is_reissued_when_the_certificate_profile_changes(tmp_path):
    import json

    folder = tmp_path / "h"
    cert, key, ca = https.certificate(folder, ["localhost"], ["127.0.0.1"])
    before, authority, private = cert.read_bytes(), ca.read_bytes(), key.read_bytes()
    facts = json.loads((folder / "facts").read_text())
    facts.pop("profile")
    (folder / "facts").write_text(json.dumps(facts))
    https.certificate(folder, ["localhost"], ["127.0.0.1"])
    assert cert.read_bytes() != before
    assert ca.read_bytes() == authority and key.read_bytes() == private


@pytest.mark.parametrize("address", ["8.8.8.8", "2001:4860::1", "::1"])
def test_authority_rejects_public_addresses_and_the_unsupported_ipv6_family(
    tmp_path, address
):
    # IPv6 requires a separately decided authority/trust migration; this release's discovered SANs are IPv4.
    cert, _, ca = https.certificate(tmp_path / "h", ["localhost"], [address])
    assert "permitted subtree violation" in _verify(ca, cert)
