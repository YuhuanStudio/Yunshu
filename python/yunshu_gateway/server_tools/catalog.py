"""The search providers Yunshu can use: what each needs, what its terms say, and whether this server runs it.

The console's search providers page reads this beside the live health table (``metasearch.health_snapshot``); nothing
here changes behaviour. The licence line is a pointer to the provider's own terms, not legal advice.
"""

from __future__ import annotations

from dataclasses import dataclass

from yunshu_engine import settings

from . import livedata, metasearch, search


@dataclass(frozen=True)
class ProviderInfo:
    id: str
    label: str
    keyless: bool
    key_setting: str | None
    licence: str
    note: str = ""
    optin_setting: str | None = None


CATALOG: tuple[ProviderInfo, ...] = (
    ProviderInfo(
        "ddg_html",
        "DuckDuckGo (HTML)",
        True,
        None,
        "no API terms for automated use; best effort",
        "answers a bot challenge from many hosts; opt-in",
        "YUNSHU_WEB_DDG",
    ),
    ProviderInfo(
        "wttr_in",
        "wttr.in weather",
        True,
        None,
        "free best-effort service, no SLA",
        "weather questions only",
    ),
    ProviderInfo(
        "google_news",
        "Google News RSS",
        True,
        None,
        "public feed; Google's terms restrict automated use",
        "news and time-sensitive questions only",
    ),
    ProviderInfo(
        "wikipedia",
        "Wikipedia",
        True,
        None,
        "Wikimedia API; text CC BY-SA 4.0",
        "encyclopedia articles only",
    ),
    ProviderInfo(
        "mwmbl",
        "Mwmbl",
        True,
        None,
        "data CC BY-NC-SA 4.0 (noncommercial)",
        "open small-web index; explicit opt-in",
        "YUNSHU_WEB_MWMBL",
    ),
    ProviderInfo(
        "marginalia",
        "Marginalia",
        False,
        "YUNSHU_MARGINALIA_API_KEY",
        "API data CC BY-NC-SA 4.0; commercial keys have separate terms",
        "small-web index",
    ),
    ProviderInfo(
        "mojeek",
        "Mojeek",
        False,
        "YUNSHU_MOJEEK_API_KEY",
        "Mojeek API terms (key required)",
        "independent index",
    ),
    ProviderInfo(
        "brave",
        "Brave Search",
        False,
        "YUNSHU_BRAVE_API_KEY",
        "Brave Search API terms (key required)",
    ),
    ProviderInfo(
        "tavily",
        "Tavily",
        False,
        "YUNSHU_TAVILY_API_KEY",
        "Tavily terms (key required)",
    ),
    ProviderInfo("exa", "Exa", False, "YUNSHU_EXA_API_KEY", "Exa terms (key required)"),
    ProviderInfo(
        "serper",
        "Serper",
        False,
        "YUNSHU_SERPER_API_KEY",
        "Serper terms (key required)",
        "Google results",
    ),
    ProviderInfo(
        "perplexity",
        "Perplexity Search",
        False,
        "YUNSHU_PERPLEXITY_API_KEY",
        "Perplexity API terms (key required)",
    ),
    ProviderInfo(
        "searxng",
        "SearXNG",
        False,
        "YUNSHU_SEARXNG_URL",
        "self-hosted AGPL-3.0 software; results follow each upstream engine's terms",
        "set the instance URL",
    ),
)


def provider_rows() -> list[dict]:
    """One row per provider: configured / enabled / taking part in auto search, plus live health when it has run."""
    off = search.disabled_providers()
    keyless_on = bool(settings.get("YUNSHU_WEB_KEYLESS"))
    rows = []
    for info in CATALOG:
        if info.keyless:
            configured = keyless_on
        else:
            configured = (
                bool(settings.get(info.key_setting)) if info.key_setting else False
            )
        optin = bool(settings.get(info.optin_setting)) if info.optin_setting else True
        enabled = info.id not in off and optin
        participates = configured and enabled
        provider = build_provider(info.id)
        h = metasearch.health_of(provider) if provider else None
        paused = max(
            provider.paused() if provider else 0.0,
            float((h or {}).get("backoff_seconds") or 0),
        )
        rows.append(
            {
                "id": info.id,
                "label": info.label,
                "keyless": info.keyless,
                "key_setting": info.key_setting,
                "licence": info.licence,
                "note": info.note,
                "optin_setting": info.optin_setting,
                "configured": configured,
                "disabled": info.id in off,
                "enabled": enabled,
                "active": participates,
                "health": None
                if not h and not paused
                else {
                    "requests": (h or {}).get("requests"),
                    "success_rate": (h or {}).get("success_rate"),
                    "latency_ms": (h or {}).get("latency_ms"),
                    "last_error": (h or {}).get("last_error") or None,
                    "last_reason": (h or {}).get("last_reason") or None,
                    "last_status": (h or {}).get("last_status"),
                    "last_at": (h or {}).get("last_at") or None,
                    "last_test": bool((h or {}).get("last_test")),
                    "backoff_seconds": paused,
                },
            }
        )
    return rows


def build_provider(provider_id: str):
    """A provider instance for one test query (None when it cannot run: no key, unknown id)."""
    info = next((i for i in CATALOG if i.id == provider_id), None)
    if info is None:
        return None
    if provider_id == "ddg_html":
        return search.DuckDuckGo()
    if provider_id == "wikipedia":
        return search.Wikipedia()
    if provider_id == "mwmbl":
        return metasearch.Mwmbl()
    if provider_id == "wttr_in":
        return livedata.WttrIn()
    if provider_id == "google_news":
        return livedata.GoogleNews()
    key = settings.get(info.key_setting) if info.key_setting else None
    if not key:
        return None
    if provider_id == "searxng":
        return search.SearXNG(key)
    cls = {
        "marginalia": metasearch.Marginalia,
        "mojeek": metasearch.Mojeek,
        "brave": search.Brave,
        "tavily": search.Tavily,
        "exa": search.Exa,
        "serper": search.Serper,
        "perplexity": search.Perplexity,
    }[provider_id]
    return cls(key)
