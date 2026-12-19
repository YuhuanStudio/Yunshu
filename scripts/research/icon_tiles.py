"""Count blank icon tiles from a page's DOM facts (SPEC-53 screenshots)."""

from __future__ import annotations

from typing import Any

# Run in the page: every model/provider icon slot with whether it holds a loaded image.
COLLECT_JS = """
() => {
  const slots = [...document.querySelectorAll('[data-icon-slot]')].map(s => {
    const img = s.querySelector('img');
    return { img: !!img, loaded: !!img && img.complete && img.naturalWidth > 0 };
  });
  const providers = [...document.querySelectorAll('[data-testid^="search-provider-"]')]
    .filter(e => /^search-provider-[a-z0-9_]+$/.test(e.getAttribute('data-testid')))
    .map(e => {
      const img = e.querySelector('img');
      return { id: e.getAttribute('data-testid'), loaded: !!img && img.complete && img.naturalWidth > 0 };
    });
  return { slots, providers };
}
"""


def summarize(facts: dict[str, Any]) -> dict[str, int]:
    """Blank = a tile with no loaded image (neutral glyph tile or broken image)."""
    slots = facts.get("slots", [])
    providers = facts.get("providers", [])
    return {
        "model_tiles": len(slots),
        "model_blank": sum(1 for s in slots if not s["loaded"]),
        "provider_tiles": len(providers),
        "provider_blank": sum(1 for p in providers if not p["loaded"]),
    }
