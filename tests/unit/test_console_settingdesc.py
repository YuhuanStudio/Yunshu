"""Every setting in the engine registry has a console description in en, zh-TW and zh-CN.

`frontend/scripts/check-i18n.mjs` fails on a missing `settingdesc.<NAME>` key, but only in the frontend CI job; a
setting added here alone broke `pnpm test` unnoticed. This is the same check on the Python side (no node needed).
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCALES = ("en", "zh-TW", "zh-CN")


def test_every_setting_has_a_console_description():
    registry = (ROOT / "python/yunshu_engine/settings.py").read_text()
    names = re.findall(r'^\s*_add\(\s*"(YUNSHU_[A-Z0-9_]+)"', registry, re.M)
    assert len(names) > 50
    missing = []
    for loc in LOCALES:
        text = (ROOT / f"frontend/src/i18n/locales/{loc}/settingdesc.ts").read_text()
        have = set(re.findall(r"^\s*(YUNSHU_[A-Z0-9_]+):", text, re.M))
        missing += [f"{loc}: {n}" for n in names if n not in have]
    assert not missing, (
        "add settingdesc entries in frontend/src/i18n/locales/*/settingdesc.ts:\n"
        + "\n".join(missing)
    )
