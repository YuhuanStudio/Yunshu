"""The engine credential that earlier development builds of the console left in a file of an agent.

Those builds kept one folder for each agent, which may hold sessions and settings of the person's: nothing is deleted.
Only the credential the console wrote there itself is taken out, once, at the first start that finds it.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_DONE = ".credentials-removed"
# the one file the console wrote a credential into (the others named an environment variable)
PI_MODELS = Path("pi") / "agent" / "models.json"


def remove_credentials(root: Path) -> None:
    """``root`` is the agent folder (``~/.yunshu/agent``)."""
    if not root.is_dir() or (root / _DONE).exists():
        return
    path = root / PI_MODELS
    if path.is_file() and not path.is_symlink():
        try:
            told = json.loads(path.read_text())
            provider = told["providers"]["yunshu"]
            key = provider["apiKey"]
        except (KeyError, TypeError):
            key = provider = None  # not what the console wrote
        except (OSError, ValueError):
            key = provider = None
            logger.warning(
                "%s could not be read: it may still hold the engine credential", path
            )
        if provider is not None and key != "none":
            provider["apiKey"] = "none"
            try:
                path.write_text(json.dumps(told))
                os.chmod(path, 0o600)
            except OSError:
                logger.warning("%s still holds the engine credential", path)
                return  # tried again at the next start
    with contextlib.suppress(OSError):
        (root / _DONE).touch()
