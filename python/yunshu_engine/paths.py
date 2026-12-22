"""Where Yunshu keeps things on disk when nothing is configured.

One place for the per-user locations, so the CLI, the gateway and the
launchd service agree:

- models: ``YUNSHU_MODELS_DIR``, else ``~/.yunshu/models``
- APC SSD tier: ``YUNSHU_APC_DISK_DIR``, else ``~/.yunshu/cache/apc``
- service logs: ``~/Library/Logs/Yunshu``
- launchd agents: ``~/Library/LaunchAgents/<SERVICE_LABEL>.plist`` (the engine) and
  ``<CONSOLE_SERVICE_LABEL>.plist`` (the console process)
"""

from __future__ import annotations

from pathlib import Path

from . import settings

SERVICE_LABEL = "com.yuhuanstudio.yunshu"
# The console runs as its own launchd job, so it keeps recording while the engine restarts.
CONSOLE_SERVICE_LABEL = "com.yuhuanstudio.yunshu.console"


def home() -> Path:
    """The state directory: ``YUNSHU_HOME``, else ``~/.yunshu``."""
    configured = settings.get("YUNSHU_HOME")
    return Path(configured).expanduser() if configured else Path.home() / ".yunshu"


def models_dir() -> Path:
    configured = settings.get("YUNSHU_MODELS_DIR")
    if configured:
        return Path(configured).expanduser()
    return home() / "models"


def apc_dir() -> Path | None:
    """The APC SSD tier directory, or None when the tier is switched off."""
    if not settings.get_bool("YUNSHU_APC_DISK"):
        return None
    configured = settings.get("YUNSHU_APC_DISK_DIR")
    if configured:
        return Path(configured).expanduser()
    return home() / "cache" / "apc"


def log_dir() -> Path:
    return Path.home() / "Library" / "Logs" / "Yunshu"


def log_file() -> Path:
    """The engine's own log (the service log under launchd, the file the diagnostics bundle reads)."""
    return log_dir() / "yunshu.log"


def console_launch_agent_plist() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{CONSOLE_SERVICE_LABEL}.plist"


def launch_agent_plist() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{SERVICE_LABEL}.plist"


def media_dir() -> str:
    """Directory local media paths must live under (also where the gateway stages uploads)."""
    import os

    return settings.get("YUNSHU_MEDIA_DIR") or os.path.join(
        os.environ.get("TMPDIR", "/tmp"), "yunshu_media"
    )


def stage_media_file(suffix: str):
    """A NamedTemporaryFile(delete=False) inside the media dir, so the VLM path accepts it."""
    import os
    import tempfile

    d = media_dir()
    os.makedirs(d, exist_ok=True)
    return tempfile.NamedTemporaryFile(suffix=suffix, dir=d, delete=False)  # noqa: SIM115


def private_media_path() -> str:
    """Where decoded request media (base64 / downloaded images, audio, video) are written.
    A fixed per-user name under the system temp dir, so the sandbox deny list can name it
    without creating it. Shared system temp is readable by sandboxed code; this directory is not."""
    import os
    import tempfile

    return os.path.join(tempfile.gettempdir(), f"yunshu_decoded_{os.getuid()}")


def private_media_paths() -> list[str]:
    """``private_media_path()`` as given and with symlinks resolved (macOS ``TMPDIR`` is under
    ``/var/folders``, a symlink to ``/private/var/folders``): a deny list must name both, as
    the sandbox may compare either spelling. One entry when they agree."""
    import os

    given = private_media_path()
    real = os.path.realpath(given)
    return [given] if real == given else [given, real]


def private_media_dir() -> str:
    """``private_media_path()``, created 0700 (a symlink or someone else's directory is refused)."""
    import contextlib
    import os
    import stat

    d = private_media_path()
    with contextlib.suppress(FileExistsError):
        os.mkdir(d, 0o700)
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise RuntimeError(f"{d} is not a private directory owned by this user")
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(d, 0o700)
    return d


def confine_local_media(path: str) -> str:
    """SECURITY: validate that a local filesystem path used for VLM
    media input (image/audio/video) is within the configured `YUNSHU_MEDIA_DIR`.

    Without this check, an authenticated user can pass `file:///etc/passwd` or
    a bare `/etc/passwd` path and exfiltrate sensitive host files via the VLM
    output. With `YUNSHU_ALLOW_LOCAL_FILES` unset, only paths under
    `YUNSHU_MEDIA_DIR` (default: `$TMPDIR/yunshu_media`) are allowed. Set
    `YUNSHU_ALLOW_LOCAL_FILES=1` to opt back into the legacy unrestricted
    behavior (NOT recommended when the API is reachable by anyone but the owner).

    Returns the resolved absolute path on success.
    Raises ValueError if the path escapes the allow-listed directory.
    """
    if settings.get_bool("YUNSHU_ALLOW_LOCAL_FILES"):
        return path

    media_root = Path(media_dir()).resolve()
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(media_root)
    except ValueError as e:
        raise ValueError(
            f"Local file access blocked: {path} is not under YUNSHU_MEDIA_DIR={media_root}. "
            f"Set YUNSHU_ALLOW_LOCAL_FILES=1 to bypass (NOT recommended when the API is reachable by anyone but the owner)."
        ) from e
    return str(resolved)
