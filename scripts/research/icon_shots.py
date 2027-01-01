"""Before/after icon screenshots and blank-tile counts against the throwaway engine (SPEC-53).

CPU only (headless Chromium against consoles that icon_shots_server.py started under gpuq).
Usage: icon_shots.py --before-port P --after-port Q --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from icon_tiles import COLLECT_JS, summarize  # noqa: E402

PAGES = (
    ("models", "#/models", None),
    ("chat_model_menu", "#/playground", "menu"),
    ("search_providers", "#/settings/network", None),
)


def settle(page, seconds: float = 6.0) -> None:
    page.wait_for_load_state("load")  # the console polls, so networkidle never arrives
    time.sleep(seconds)  # engine icon fetches + lazy chunks


def open_menu(page) -> bool:
    for sel in (
        'button:has-text("Test model")',
        'button[role="combobox"]',
        '[role="combobox"]',
    ):
        loc = page.locator(sel).first
        if loc.count():
            try:
                loc.click(timeout=3000)
                time.sleep(2)
                return True
            except Exception:
                continue
    return False


def run(playwright, label: str, port: int, out: Path) -> dict:
    exe = os.environ.get("ICON_SHOTS_CHROMIUM")
    kwargs = {"executable_path": exe} if exe else {}
    browser = playwright.chromium.launch(**kwargs)
    ctx = browser.new_context(viewport={"width": 1440, "height": 1000}, locale="en-US")
    page = ctx.new_page()
    result: dict = {}
    for name, hash_, action in PAGES:
        page.goto(f"http://127.0.0.1:{port}/{hash_}")
        settle(page)
        opened = None
        if action == "menu":
            opened = open_menu(page)
            settle(page, 3)
        facts = page.evaluate(COLLECT_JS)
        if name == "search_providers":
            page.locator(
                '[data-testid="search-provider-brave"]'
            ).scroll_into_view_if_needed()
            time.sleep(1)
        page.screenshot(path=str(out / f"{label}_{name}.png"))
        result[name] = {**summarize(facts), "menu_opened": opened}
        print(label, name, result[name], flush=True)
    browser.close()
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before-port", type=int, required=True)
    ap.add_argument("--after-port", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        res = {
            "before": run(p, "before", a.before_port, out),
            "after": run(p, "after", a.after_port, out),
        }
    (out / "blank_tiles.json").write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
