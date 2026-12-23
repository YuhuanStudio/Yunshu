"""Make misaki's Japanese reader importable without two packages that have no wheels.

``misaki.ja`` imports ``pyopenjtalk`` and ``misaki.cutlet`` imports ``mojimoji`` when the module loads. Kokoro uses
misaki's default reader (cutlet: fugashi + a UniDic dictionary), which never calls pyopenjtalk and calls mojimoji only
to change character width, which jaconv also does. Each stand-in is registered only when the real package is absent.
"""

from __future__ import annotations

import importlib.util
import sys
import types

_NEEDED = ("fugashi", "jaconv")


def _absent(name: str) -> bool:
    return name not in sys.modules and importlib.util.find_spec(name) is None


def ensure_japanese_reader() -> None:
    """Raise ImportError naming the packages to install, or leave ``misaki.ja`` importable."""
    missing = [n for n in _NEEDED if _absent(n)]
    if _absent("unidic_lite") and _absent("unidic"):
        missing.append("unidic-lite")
    if missing:
        raise ImportError(
            f"Japanese speech needs {', '.join(missing)}: install the audio-ja extra "
            f"(uv pip install 'yunshu[audio-ja]')"
        )
    if _absent("pyopenjtalk"):
        sys.modules["pyopenjtalk"] = types.ModuleType("pyopenjtalk")
    if _absent("mojimoji"):
        import jaconv

        def zen_to_han(text, kana=True, digit=True, ascii=True):
            return jaconv.z2h(text, kana=kana, digit=digit, ascii=ascii)

        def han_to_zen(text, kana=True, digit=True, ascii=True):
            return jaconv.h2z(text, kana=kana, digit=digit, ascii=ascii)

        shim = types.ModuleType("mojimoji")
        shim.__dict__.update(zen_to_han=zen_to_han, han_to_zen=han_to_zen)
        sys.modules["mojimoji"] = shim
