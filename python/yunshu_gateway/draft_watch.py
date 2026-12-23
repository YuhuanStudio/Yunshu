"""An alarm for a drafter that stops being accepted (B-170).

Speculative decoding is lossless, so a drafter that has gone wrong (a changed checkpoint, a kernel
regression) costs speed and nothing says so. Per model and drafter kind this keeps the share of drafted
tokens that were accepted: a baseline learnt from earlier traffic (kept across restarts) and the latest
window. Acceptance moves with the text (code drafts better than prose), so the window is long and only a
drop to half the usual share raises.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from yunshu_engine import settings

logger = logging.getLogger(__name__)


class DraftWatch:
    WINDOW = 20_000  # drafted tokens in one measurement
    LEARN = 3  # windows averaged before there is a baseline to compare with
    RAISE_BELOW = 0.5  # of the baseline
    CLEAR_ABOVE = 0.7  # of the baseline
    FLOOR = 0.15  # a baseline lower than this is not worth an alarm

    def __init__(self, path: Path | None = None):
        self._given = path
        self._lock = threading.Lock()
        self._state: dict[str, dict[str, Any]] | None = None
        self._window: dict[str, list[int]] = {}  # key -> [drafted, accepted]
        self._alarms: dict[str, dict[str, Any]] = {}

    def _path(self) -> Path:
        return self._given or settings.state_dir() / "drafter-baselines.json"

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._state is None:
            try:
                raw = json.loads(self._path().read_text())
                self._state = {
                    k: v
                    for k, v in raw.items()
                    if isinstance(v, dict) and "baseline" in v and "windows" in v
                }
            except (OSError, ValueError, AttributeError):
                self._state = {}
        return self._state

    def _save(self) -> None:
        path = self._path()
        tmp = path.with_name(path.name + ".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self._state))
            os.replace(tmp, path)
        except OSError:
            logger.debug("drafter baselines not saved", exc_info=True)

    def observe(self, model: str | None, speculative: dict | None) -> None:
        """Count one finished request's ``speculative`` stats."""
        spec = speculative or {}
        drafted, accepted = spec.get("drafted"), spec.get("accepted")
        if not model or not drafted or accepted is None:
            return
        key = f"{model}|{spec.get('mode') or 'draft'}"
        with self._lock:
            window = self._window.setdefault(key, [0, 0])
            window[0] += int(drafted)
            window[1] += int(accepted)
            if window[0] < self.WINDOW:
                return
            rate = window[1] / window[0]
            self._window[key] = [0, 0]
            self._judge(key, rate)

    def _judge(self, key: str, rate: float) -> None:
        state = self._load()
        entry = state.get(key) or {"baseline": rate, "windows": 0}
        base = entry["baseline"]
        model, _, mode = key.rpartition("|")
        if entry["windows"] < self.LEARN:
            entry["baseline"] = (base * entry["windows"] + rate) / (
                entry["windows"] + 1
            )
            entry["windows"] += 1
        elif base >= self.FLOOR and rate < base * self.RAISE_BELOW:
            if key not in self._alarms:
                logger.warning(
                    "Drafter for %s (%s) is accepted at %.0f%%, usually %.0f%%: decoding is slower than it was",
                    model,
                    mode,
                    rate * 100,
                    base * 100,
                )
                self._alarms[key] = {"model": model, "mode": mode, "since": time.time()}
            self._alarms[key].update(acceptance=round(rate, 3), baseline=round(base, 3))
        else:
            if key in self._alarms:
                if rate < base * self.CLEAR_ABOVE:
                    self._alarms[key].update(acceptance=round(rate, 3))
                    return
                del self._alarms[key]
            entry["baseline"] = base * 0.95 + rate * 0.05  # a bad window never moves it
        state[key] = entry
        self._save()

    def alarms(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for _, v in sorted(self._alarms.items())]


watch = DraftWatch()
