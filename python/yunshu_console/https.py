"""HTTPS for the console on the home network, with a certificate this Mac makes itself.

Browsers hand the microphone, the camera and notifications only to a page from HTTPS or from the same machine, so a live
talk from a phone or a laptop needs it. The console therefore answers on a second port in TLS. The certificate is signed
by an authority made here once and kept in ``~/.yunshu/https`` (its key readable by this user only). The authority may
sign nothing but ``.local`` names, ``localhost`` and private addresses, so a device that trusts it trusts it for nothing
else. macOS brings the ``openssl`` that makes them.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import ipaddress
import json
import logging
import os
import re
import socket
import ssl
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_OPENSSL = "/usr/bin/openssl"
_CA_DAYS = 3650
_DAYS = 397  # the longest Apple's systems accept
_RENEW_S = 30 * 86400
_PERMITTED = (
    "DNS:local",
    "DNS:localhost",
    "IP:127.0.0.0/255.0.0.0",
    "IP:10.0.0.0/255.0.0.0",
    "IP:172.16.0.0/255.240.0.0",
    "IP:192.168.0.0/255.255.0.0",
    "IP:169.254.0.0/255.255.0.0",
    "IP:100.64.0.0/255.192.0.0",
)
_ALLOWED = tuple(ipaddress.ip_network(p[3:]) for p in _PERMITTED if p[:3] == "IP:")


def names_of_this_mac() -> tuple[list[str], list[str]]:
    """The ``.local`` names and private IPv4 addresses other devices reach this Mac by."""
    names = ["localhost"]
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        said = subprocess.run(
            ["/usr/sbin/scutil", "--get", "LocalHostName"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        if said:
            names.append(f"{said}.local".lower())
    host = socket.gethostname().lower()
    if host.endswith(".local"):
        names.append(host)
    found = ["127.0.0.1"]
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        table = subprocess.run(
            ["/sbin/ifconfig", "-a"], capture_output=True, text=True, timeout=5
        ).stdout
        found += re.findall(r"^\s+inet (\d+\.\d+\.\d+\.\d+) ", table, re.M)
    addresses = [
        a for a in found if any(ipaddress.ip_address(a) in n for n in _ALLOWED)
    ]
    return list(dict.fromkeys(names)), sorted(dict.fromkeys(addresses))


def _openssl(*args: str, cwd: Path) -> None:
    done = subprocess.run(
        [_OPENSSL, *args], cwd=cwd, capture_output=True, text=True, timeout=30
    )
    if done.returncode:
        raise RuntimeError(f"openssl {args[0]}: {done.stderr.strip()[-300:]}")


def _key(path: Path) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
    finally:
        os.close(fd)
    _openssl(
        "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(path),
        cwd=path.parent,
    )  # fmt: skip
    os.chmod(path, 0o600)


def _authority(folder: Path) -> tuple[Path, Path]:
    cert, key = folder / "authority.crt", folder / "authority.key"
    if cert.is_file() and key.is_file():
        return cert, key
    # Failed openssl/disk writes must not leave a partial authority that the next start trusts as complete.
    with tempfile.TemporaryDirectory(dir=folder) as made:
        staged_cert, staged_key = _make_authority(Path(made))
        os.replace(staged_key, key)
        os.replace(staged_cert, cert)
    return cert, key


def _make_authority(folder: Path) -> tuple[Path, Path]:
    cert, key = folder / "authority.crt", folder / "authority.key"
    _key(key)
    label = socket.gethostname().split(".")[0][:40]
    config = folder / "authority.cnf"
    config.write_text(
        "[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n"
        f"[dn]\nCN=Yunshu on {re.sub(r'[^A-Za-z0-9 -]', '', label) or 'this Mac'}\n"
        "[v3]\nbasicConstraints=critical,CA:TRUE,pathlen:0\nkeyUsage=critical,keyCertSign,cRLSign\n"
        "subjectKeyIdentifier=hash\n"
        f"nameConstraints=critical,{','.join('permitted;' + p for p in _PERMITTED)}\n"
    )
    _openssl(
        "req", "-x509", "-new", "-sha256", "-key", str(key), "-days", str(_CA_DAYS),
        "-config", str(config), "-out", str(cert),
        cwd=folder,
    )  # fmt: skip
    return cert, key


def certificate(
    folder: Path, names: list[str], addresses: list[str], now: float | None = None
) -> tuple[Path, Path, Path]:
    """(certificate, key, authority) for these names, made anew when they changed or it runs out soon."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    # Both processes and threads can start consoles together. Keep one authority and one leaf pair.
    fd = os.open(folder / ".lock", os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(fd, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _certificate(folder, names, addresses, now)


def _certificate(
    folder: Path, names: list[str], addresses: list[str], now: float | None
) -> tuple[Path, Path, Path]:
    now = time.time() if now is None else now
    ca, ca_key = _authority(folder)
    cert, key, facts = folder / "console.crt", folder / "console.key", folder / "facts"
    wanted = {"names": sorted(names), "addresses": sorted(addresses), "profile": 2}
    with contextlib.suppress(OSError, ValueError):
        had: dict[str, Any] = json.loads(facts.read_text())
        if (
            {k: had.get(k) for k in wanted} == wanted
            and had["until"] - now > _RENEW_S
            and cert.is_file()
            and key.is_file()
        ):
            return cert, key, ca
    with tempfile.TemporaryDirectory(dir=folder) as made:
        at = Path(made)
        signing_key = key if key.is_file() else at / "k"
        if signing_key != key:
            _key(signing_key)
        sans = [f"DNS:{n}" for n in names] + [f"IP:{a}" for a in addresses]
        (at / "ext").write_text(
            "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
            "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n"
            f"extendedKeyUsage=serverAuth\nsubjectAltName={','.join(sans)}\n"
        )
        (at / "req").write_text(
            "[req]\ndistinguished_name=dn\nprompt=no\n[dn]\nCN=Yunshu console\n"
        )
        _openssl(
            "req", "-new", "-sha256", "-key", str(signing_key), "-config", "req", "-out", "csr",
            cwd=at,
        )  # fmt: skip
        serial = str(int.from_bytes(os.urandom(15), "big") | 1)
        _openssl(
            "x509", "-req", "-sha256", "-in", "csr", "-CA", str(ca), "-CAkey", str(ca_key),
            "-set_serial", serial, "-days", str(_DAYS), "-extfile", "ext", "-out", "c",
            cwd=at,
        )  # fmt: skip
        # the browser is given the authority too, so that it can say who signed
        (at / "chain").write_bytes((at / "c").read_bytes() + ca.read_bytes())
        # Renew only the certificate: another console may load these paths after our lock is released.
        # Keeping its private key avoids any intermediate key/certificate mismatch.
        if signing_key != key:
            os.replace(signing_key, key)
        os.replace(at / "chain", cert)
    facts.write_text(json.dumps({**wanted, "until": now + _DAYS * 86400}))
    return cert, key, ca


def prepare(home: Path) -> tuple[Path, Path, Path] | None:
    """The console's certificate, or None with the reason in the log: plain HTTP goes on without it."""
    try:
        return certificate(home / "https", *names_of_this_mac())
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        logger.warning("no HTTPS for the console: %s", exc)
        return None


async def renew(
    context: ssl.SSLContext, home: Path, *, interval: float = 300.0
) -> None:
    """Refresh the running listener's certificate after address changes and before expiry."""

    def reload() -> None:
        if made := prepare(home):
            cert, key, _ = made
            try:
                context.load_cert_chain(cert, key)
            except OSError as exc:
                # A failed refresh leaves the context's existing certificate serving.
                logger.warning("could not refresh console HTTPS: %s", exc)

    while True:
        await asyncio.sleep(interval)
        await asyncio.to_thread(reload)
