"""Keyless web search reliability probe (CPU only, real HTTP): success rate, latency and answer-bearing top 5
of every source that needs no account, over 20 varied queries (English and Chinese, facts, weather, news).

    PYTHONPATH=python python scripts/research/keyless_probe.py --out docs/research/s48/keyless.json

Judging is mechanical and written down: a query lists `expect` words; a source "answers" when any of its top 5
rows (title + snippet + url) contains one. `fact` is stricter for live data: a row whose snippet carries a
number with a unit (temperature, score) . Latency is wall time of one call under the production 4 s deadline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path
from urllib.parse import quote

import httpx

QUERIES: list[dict] = [
    {"q": "capital of France", "expect": r"paris", "kind": "fact"},
    {"q": "who wrote Pride and Prejudice", "expect": r"austen", "kind": "fact"},
    {
        "q": "Python asyncio gather documentation",
        "expect": r"asyncio|gather",
        "kind": "tech",
    },
    {"q": "Apple M5 chip release", "expect": r"m5", "kind": "tech"},
    {"q": "MLX array framework Apple", "expect": r"mlx", "kind": "tech"},
    {"q": "Qwen3 model release", "expect": r"qwen", "kind": "tech"},
    {
        "q": "台北天氣",
        "expect": r"天氣|氣象|weather|台北|臺北|taipei",
        "kind": "weather",
    },
    {
        "q": "查詢今日台北天氣",
        "expect": r"天氣|氣象|weather|台北|臺北|taipei",
        "kind": "weather",
    },
    {"q": "weather in Taipei today", "expect": r"taipei|weather", "kind": "weather"},
    {"q": "東京 今日 天気", "expect": r"天気|東京|tokyo", "kind": "weather"},
    {
        "q": "今天台北氣溫幾度",
        "expect": r"氣溫|溫度|°|度|taipei|台北",
        "kind": "weather",
    },
    {"q": "latest news Taiwan", "expect": r"taiwan|台灣|臺灣", "kind": "news"},
    {"q": "今日新聞 台灣", "expect": r"新聞|台灣|臺灣|news", "kind": "news"},
    {"q": "NVIDIA stock price today", "expect": r"nvidia|nvda", "kind": "news"},
    {"q": "台積電 股價", "expect": r"台積電|tsmc|2330", "kind": "news"},
    {"q": "愛因斯坦 出生地", "expect": r"烏爾姆|ulm|愛因斯坦|einstein", "kind": "fact"},
    {
        "q": "how to install uv python package manager",
        "expect": r"\buv\b",
        "kind": "tech",
    },
    {"q": "蘋果 iPhone 最新機型", "expect": r"iphone", "kind": "tech"},
    {"q": "Taipei 101 height", "expect": r"taipei 101|508|101", "kind": "fact"},
    {
        "q": "世界盃 冠軍 2022",
        "expect": r"阿根廷|argentina|世界盃|world cup",
        "kind": "fact",
    },
]
NUMBER_UNIT = re.compile(r"\d+(?:\.\d+)?\s*(?:°|℃|度|°C|°F|\bC\b)")
UA = {"User-Agent": "YunshuSearch/1.0 (local search probe)"}


# A live-data query is answered only by a page that carries live data: a weather service or a snippet with a temperature
# (a Wikipedia article about the city matches the words and answers nothing), a news query by a news domain.
WEATHER_HOSTS = re.compile(
    r"cwa\.gov\.tw|weather|accuweather|wttr\.in|open-meteo|windy\.com|timeanddate|tianqi|tenki|jma\.go\.jp|氣象|天氣",
    re.I,
)
NEWS_HOSTS = re.compile(
    r"news|cna\.com\.tw|udn\.com|ltn\.com\.tw|ettoday|bbc\.|reuters|apnews|cnn\.|nytimes|yahoo\.com|nhk\.or\.jp|focustaiwan|taipeitimes",
    re.I,
)


def judge(rows: list[dict], expect: str, kind: str = "fact") -> dict:
    top = rows[:5]
    text = [
        " ".join((r.get("title", ""), r.get("snippet", ""), r.get("url", ""))).lower()
        for r in top
    ]
    fact = any(
        NUMBER_UNIT.search(r.get("snippet", "") + r.get("title", "")) for r in top
    )
    urls = [r.get("url", "") for r in top]
    if kind == "weather":
        answers = fact or any(WEATHER_HOSTS.search(u) for u in urls)
    elif kind == "news":
        answers = any(NEWS_HOSTS.search(u) for u in urls)
    else:
        answers = any(re.search(expect, t, re.I) for t in text)
    return {"answers": answers, "fact": fact}


def summarise(per_query: list[dict]) -> dict:
    """Rates and latency percentiles of one source from its per-query records."""
    n = len(per_query)
    ok = [r for r in per_query if r["ok"] and r["rows"]]
    lat = sorted(r["ms"] for r in per_query)

    def pct(p: float) -> float:
        return lat[min(len(lat) - 1, int(p * len(lat)))] if lat else 0.0

    return {
        "n": n,
        "success": len(ok) / n if n else 0.0,
        "answers": sum(1 for r in ok if r["answers"]) / n if n else 0.0,
        "fact": sum(1 for r in ok if r["fact"]) / n if n else 0.0,
        "p50_ms": round(statistics.median(lat), 0) if lat else 0.0,
        "p95_ms": round(pct(0.95), 0),
        "errors": sorted({r["error"] for r in per_query if r.get("error")}),
    }


def _rows(items, t="title", s="snippet", u="url") -> list[dict]:
    return [
        {"title": i.get(t, ""), "snippet": i.get(s, ""), "url": i.get(u, "")}
        for i in items
    ]


async def _repo_provider(
    factory_name: str, q: str, client: httpx.AsyncClient, lang: str | None
):
    from yunshu_gateway.server_tools import metasearch, search

    prov = {
        "ddg_html": search.DuckDuckGo,
        "wikipedia": search.Wikipedia,
        "mwmbl": metasearch.Mwmbl,
    }.get(factory_name)
    prov = prov() if prov else metasearch.Marginalia("public")
    rows = await prov.search(
        q, limit=5, client=client, options={"language": lang} if lang else {}
    )
    return [{"title": r.title, "snippet": r.snippet, "url": r.url} for r in rows]


async def open_meteo(q, client):
    """Candidate: geocode a place in the query, then the current forecast (CC BY 4.0, free for non-commercial use)."""
    place = re.sub(
        r"(查詢|今日|今天|天氣|天気|氣溫|幾度|weather|in|today|\s)+", " ", q, flags=re.I
    ).strip()
    if not place:
        return []
    g = await client.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": place, "count": 1, "language": "zh"},
    )
    g.raise_for_status()
    hit = (g.json().get("results") or [None])[0]
    if not hit:
        return []
    w = await client.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": hit["latitude"],
            "longitude": hit["longitude"],
            "current": "temperature_2m,weather_code,wind_speed_10m",
            "timezone": "auto",
        },
    )
    w.raise_for_status()
    cur = w.json()["current"]
    return [
        {
            "title": f"{hit['name']} current weather",
            "snippet": f"{cur['temperature_2m']}°C, wind {cur['wind_speed_10m']} km/h, code {cur['weather_code']} at {cur['time']}",
            "url": "https://open-meteo.com/",
        }
    ]


async def wttr(q, client):
    """Candidate: wttr.in one-line text (free, best effort)."""
    place = re.sub(
        r"(查詢|今日|今天|天氣|天気|氣溫|幾度|weather|in|today|\s)+", " ", q, flags=re.I
    ).strip()
    if not place:
        return []
    r = await client.get(
        f"https://wttr.in/{quote(place)}",
        params={"format": "%l: %C %t", "lang": "zh-tw"},
    )
    r.raise_for_status()
    return [
        {
            "title": f"wttr.in {place}",
            "snippet": r.text.strip(),
            "url": "https://wttr.in/" + quote(place),
        }
    ]


async def google_news_rss(q, client):
    """Candidate: Google News RSS (keyless; Google's terms restrict automated use, so measured only)."""
    r = await client.get(
        "https://news.google.com/rss/search",
        params={"q": q, "hl": "zh-TW", "gl": "TW", "ceid": "TW:zh-Hant"},
    )
    r.raise_for_status()
    items = re.findall(
        r"<item>.*?<title>(.*?)</title>.*?<link>(.*?)</link>", r.text, re.S
    )
    return [{"title": t, "snippet": t, "url": u} for t, u in items[:5]]


async def gdelt(q, client):
    """Candidate: GDELT DOC 2.0 article list (keyless, rate limited to one request per 5 s)."""
    r = await client.get(
        "https://api.gdeltproject.org/api/v2/doc/docsearch",
        params={"query": q, "mode": "artlist", "format": "json", "maxrecords": 5},
    )
    r.raise_for_status()
    return [
        {
            "title": a.get("title", ""),
            "snippet": a.get("title", ""),
            "url": a.get("url", ""),
        }
        for a in r.json().get("articles", [])
    ]


async def auto_keyless(q, client):
    """The shipped keyless auto set (Wikipedia + wttr.in + Google News RSS; DuckDuckGo is opt-in) through the real metasearch."""
    from yunshu_gateway.server_tools import livedata, metasearch, search

    prov = metasearch.Metasearch(
        [search.Wikipedia(), livedata.WttrIn(), livedata.GoogleNews()]
    )
    rows = await prov.search(q, limit=5, client=client, options={})
    out = [{"title": r.title, "snippet": r.snippet, "url": r.url} for r in rows]
    return out


async def live_provider(name, q, client):
    from yunshu_gateway.server_tools import livedata

    prov = {"wttr_in": livedata.WttrIn, "google_news": livedata.GoogleNews}[name]()
    if not prov.accepts(q):
        return None
    rows = await prov.search(q, limit=5, client=client)
    return [{"title": r.title, "snippet": r.snippet, "url": r.url} for r in rows]


SOURCES = {
    "AUTO keyless set (shipped)": auto_keyless,
    "wttr_in (shipped provider)": lambda q, c: live_provider("wttr_in", q, c),
    "google_news (shipped provider)": lambda q, c: live_provider("google_news", q, c),
    "ddg_html": lambda q, c: _repo_provider("ddg_html", q, c, None),
    "wikipedia_auto": lambda q, c: _repo_provider("wikipedia", q, c, None),
    "wikipedia_en_only": lambda q, c: _repo_provider("wikipedia", q, c, "en"),
    "marginalia_public": lambda q, c: _repo_provider("marginalia", q, c, None),
    "mwmbl": lambda q, c: _repo_provider("mwmbl", q, c, None),
    "open_meteo*": open_meteo,
    "wttr_in*": wttr,
    "google_news_rss*": google_news_rss,
    "gdelt*": gdelt,
}
# Gaps (seconds) a source needs between calls: DDG cools down for a second, GDELT asks for one request per 5 s.
SPACING = {"ddg_html": 1.1, "gdelt*": 5.2}
KINDS = {
    "wttr_in (shipped provider)": {"weather"},
    "google_news (shipped provider)": {"news"},
    "open_meteo*": {"weather"},
    "wttr_in*": {"weather"},
    "google_news_rss*": {"news"},
    "gdelt*": {"news"},
}


async def probe(deadline: float, only: set[str] | None) -> dict:
    out: dict = {}
    # the production search client: no redirects, no proxy environment, empty cookie header
    async with httpx.AsyncClient(
        timeout=deadline + 1,
        follow_redirects=False,
        trust_env=False,
        headers={**UA, "Cookie": ""},
    ) as client:
        for name, fn in SOURCES.items():
            if only and name not in only:
                continue
            recs = []
            for item in QUERIES:
                if name in KINDS and item["kind"] not in KINDS[name]:
                    continue
                t0 = time.perf_counter()
                rec: dict = {
                    "q": item["q"],
                    "kind": item["kind"],
                    "ok": False,
                    "rows": 0,
                    "answers": False,
                    "fact": False,
                }
                try:
                    rows = await asyncio.wait_for(fn(item["q"], client), deadline) or []
                    rec.update(
                        ok=True,
                        rows=len(rows),
                        top=rows[:5],
                        **judge(rows, item["expect"], item["kind"]),
                    )
                except Exception as exc:  # noqa: BLE001 - recorded, the probe never stops on one source
                    code = getattr(exc, "code", None) or (
                        exc.response.status_code
                        if isinstance(exc, httpx.HTTPStatusError)
                        else None
                    )
                    rec["error"] = type(exc).__name__ + (f":{code}" if code else "")
                    rec["error_text"] = str(exc)[:120]
                rec["ms"] = round((time.perf_counter() - t0) * 1000)
                recs.append(rec)
                await asyncio.sleep(SPACING.get(name, 0.2))
            out[name] = {"summary": summarise(recs), "queries": recs}
            s = out[name]["summary"]
            print(
                f"{name:20s} n={s['n']:2d} ok={s['success']:.0%} answers={s['answers']:.0%} fact={s['fact']:.0%} p50={s['p50_ms']:.0f} p95={s['p95_ms']:.0f} {s['errors']}",
                flush=True,
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, default=4.0)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    res = asyncio.run(probe(a.deadline, set(a.only) if a.only else None))
    if not any(v["summary"]["success"] > 0 for v in res.values()):
        print("no source answered at all (network down?)")
        return 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(
        json.dumps(
            {
                "date": time.strftime("%Y-%m-%d %H:%M"),
                "deadline_s": a.deadline,
                "sources": res,
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
