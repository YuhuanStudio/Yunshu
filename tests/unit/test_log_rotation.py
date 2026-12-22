"""F15: service log rotation (size, age, retention) and secret redaction."""

from __future__ import annotations

import gzip
import os

from yunshu_engine import log_rotation
from yunshu_engine.log_rotation import Policy, redact, rotate


def _policy(**kw):
    base = {"max_bytes": 1000, "keep": 3, "retention_s": 0.0, "interval_s": 0.0}
    return Policy(**{**base, **kw})


def test_redact_covers_headers_keys_and_env_assignments():
    cases = [
        "Authorization: Bearer abcdef1234567890",
        "YUNSHU_AUTH_TOKEN=hunter2hunter2",
        "x-api-key: sk-abcdefghijklmnopqrstuvwx",
        "token hf_abcdefghijklmnopqrstuvwxyz0123",
        '{"api_key": "supersecretvalue"}',
        "GET /v1/x?api_key=abc123def456 HTTP/1.1",
    ]
    for line in cases:
        out = redact(line)
        assert "[REDACTED]" in out, line
        for secret in (
            "abcdef1234567890",
            "hunter2hunter2",
            "sk-abcdef",
            "hf_abcdef",
            "supersecretvalue",
            "abc123def456",
        ):
            assert secret not in out


def test_redact_keeps_ordinary_numbers():
    line = "usage max_tokens=512 completion_tokens: 42 status=200"
    assert redact(line) == line


def test_rotates_by_size_gzips_redacts_and_truncates(tmp_path):
    log = tmp_path / "yunshu.log"
    log.write_text("Authorization: Bearer topsecrettoken123\n" + "x" * 2000 + "\n")
    out = rotate(log, _policy(), now=1_800_000_000)
    assert out["rotated"] and log.stat().st_size == 0
    (arch,) = log_rotation.archives(log)
    with gzip.open(arch, "rt") as fh:
        text = fh.read()
    assert "topsecrettoken123" not in text and "[REDACTED]" in text


def test_small_fresh_log_is_not_rotated(tmp_path):
    log = tmp_path / "yunshu.log"
    log.write_text("hello\n")
    assert not rotate(log, _policy(interval_s=3600)).get("rotated")
    assert log.read_text() == "hello\n"


def test_time_rotation_after_interval(tmp_path):
    log = tmp_path / "yunshu.log"
    log.write_text("one line\n")
    old = log.stat().st_mtime - 7200
    os.utime(log, (old, old))
    # first call: no archive yet, the file's own age counts
    out = rotate(log, _policy(max_bytes=0, interval_s=3600))
    assert out["rotated"]


def test_keep_and_retention_prune_archives(tmp_path):
    log = tmp_path / "yunshu.log"
    for i in range(5):
        log.write_text("x" * 2000)
        rotate(log, _policy(keep=99), now=1_800_000_000 + i * 10)
    assert len(log_rotation.archives(log)) == 5
    out = rotate(log, _policy(keep=2), now=1_800_000_100)
    assert len(log_rotation.archives(log)) == 2 and len(out["pruned"]) == 3
    out = rotate(log, _policy(keep=99, retention_s=60), now=1_800_000_100 + 3600)
    assert log_rotation.archives(log) == []


def test_settings_are_registered():
    p = Policy.from_settings()
    assert p.max_bytes == 50 * 1024 * 1024 and p.keep == 7


def test_a_big_log_is_redacted_in_small_pieces_and_late_lines_are_kept(
    tmp_path, monkeypatch
):
    """One regex call over a 30 MB log held the interpreter lock for over a second: no token left meanwhile."""
    import gzip

    from yunshu_engine import log_rotation

    log = tmp_path / "y.log"
    line = "GET /x token=abcdefgh12345678 " + "z" * 100 + "\n"
    log.write_text(line * 20000)
    sizes, real = [], log_rotation.redact

    def redact(text):
        if not sizes:  # the server writes while the rotation runs
            with open(log, "a") as f:
                f.write("late line\n")
        sizes.append(len(text))
        return real(text)

    monkeypatch.setattr(log_rotation, "redact", redact)
    out = log_rotation.rotate(log, log_rotation.Policy(1, 3, 0, 0))
    assert out["rotated"] and log.stat().st_size == 0
    assert max(sizes) <= log_rotation.ROTATE_CHUNK_BYTES + len(line)
    with gzip.open(out["archive"], "rt") as gz:
        text = gz.read()
    assert text.count("[REDACTED]") == 20000 and "abcdefgh" not in text
    assert text.endswith("late line\n")


def test_a_line_still_being_written_is_not_cut_in_two(tmp_path, monkeypatch):
    import gzip

    from yunshu_engine import log_rotation

    log = tmp_path / "y.log"
    key = "token=abcdefgh12345678abcdefgh"
    log.write_text("first\n" + key[:14])
    real, calls = log_rotation.redact, []

    def redact(text):
        if not calls:  # the rest of the line lands while the first piece is redacted
            with open(log, "a") as f:
                f.write(key[14:] + "\n")
        calls.append(text)
        return real(text)

    monkeypatch.setattr(log_rotation, "redact", redact)
    out = log_rotation.rotate(log, log_rotation.Policy(1, 3, 0, 0))
    with gzip.open(out["archive"], "rt") as gz:
        text = gz.read()
    assert "abcdefgh" not in text and "[REDACTED]" in text and text.startswith("first")
