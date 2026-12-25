"""Keyless live-data sources for the auto metasearch: weather (wttr.in) and news (Google News RSS).

A general index cannot answer "today's weather" or "latest news": the answer is a figure or a headline from the last hours.
Each source declares by a cheap pattern (no model call) which queries it answers, so ordinary queries never touch it and its
health is only charged for queries it was asked. They take part in RRF and health backoff like every other provider; the
weather source carries a rank weight so a forecast leads the fused list for a weather question.

Terms: wttr.in is a free best-effort service (no SLA, be gentle); Google News RSS is a public feed whose terms restrict
automated use, so it is a keyless best effort and can be switched off (``YUNSHU_WEB_SEARCH_DISABLED=google_news``).
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import re
from urllib.parse import quote

import httpx

from .search import SearchError, SearchProvider, SearchResult, _raise_http

WEATHER = re.compile(
    r"天氣|天气|氣溫|气温|氣象|气象|下雨|降雨|會不會下雨|会不会下雨|溫度|温度|weather|forecast|temperature|rain\b|天気|気温|予報",
    re.I,
)
NEWS = re.compile(
    r"新聞|新闻|頭條|头条|快訊|快讯|最新消息|最新|ニュース|速報|\bnews\b|headlines?|breaking|latest|today'?s|\btoday\b|stock price|stock market|股價|股价|股市|行情|今日要聞|今日|今天",
    re.I,
)
# Words around the place name in a weather question. Every group is removed (longest first), what is left is the place.
_MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|july|august|september|october|november|december"
_DATE = re.compile(
    r"\d{4}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{1,2}|\d{1,2}\s*/\s*\d{1,2}(?:\s*/\s*\d{2,4})?"
    r"|\d{4}\s*年(?:\s*\d{1,2}\s*月)?(?:\s*\d{1,2}\s*[日號号])?|\d{1,2}\s*月\s*\d{1,2}\s*[日號号]?|\d{1,2}\s*[日號号]"
    rf"|\b(?:{_MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTHS})\b\.?",
    re.I,
)
_CJK_WORDS = """查詢 查询 查一下 查看 查 請問 请问 問 问 幫我 帮我 告訴我 告诉我 我想知道 想知道 知道 一下 看看 看 請 请 今日 今天 今晚 今早 今夜 明天 明日 後天 后天 昨天 昨日 現在 现在 目前 當前 当前
    此刻 最近 近期 未來 未来 這週 这周 這週末 本週末 本週 本周 下週 下周 週末 周末 一週 七天 七日 幾天 几天 早上 晚上 中午 下午 上午 凌晨 天氣預報 天气预报 天氣 天气 天気予報 天気 氣溫
    气温 氣象 气象 気温 溫度 温度 氣候 气候 預報 预报 予報 預測 预测 會不會下雨 会不会下雨 會不會 会不会 會下雨 会下雨 下雨 降雨 下雪 有雨 下不下雨 濕度 湿度 風速 风速 體感 体感 冷不冷
    熱不熱 热不热 帶傘 带伞 需要 要不要 是否 有沒有 有没有 有無 什麼 什么 怎麼樣 怎么样 怎樣 怎样 怎麼 怎么 如何 幾度 几度 多少度 多少 嗎 吗 呢 啊 吧 嘛 會 会 的 了 在 之 の は
    です"""
_CJK_NOISE = sorted(_CJK_WORDS.split(), key=len, reverse=True)
_CJK = re.compile("|".join(map(re.escape, _CJK_NOISE)))
_EN_WORDS = """what whats how hows is are was be it its will would does do did can could should going to the a an in for at
    of on weather forecast forecasts temperature temp temperatures rain raining rainy snow snowing today
    tonight tomorrow now currently current right this next week weekend outside there like check tell me show
    get give i need want know please conditions condition report humidity wind umbrella hot cold warm sunny
    cloudy and or near around about s"""
_EN_NOISE = frozenset(_EN_WORDS.split())
_UA = "YunshuSearch/1.0 (+https://github.com/YuhuanStudio/Yunshu)"
_HAN = re.compile(r"[㐀-鿿]")
_KANA = re.compile(r"[぀-ヿ]")
_SIMPLIFIED = re.compile(r"[们这个说时发电机关开门问间头鸡习书车东马鸟鱼]")


def geo_language(query: str) -> str:
    if _KANA.search(query):
        return "ja"
    return "zh" if _HAN.search(query) else "en"


# the geocoder answers zh in simplified script; countries and the common admin names in zh-TW for a zh-TW question
_ZH_TW = str.maketrans("湾国门韩东广庆黑龙", "灣國門韓東廣慶黑龍")
_geo_cache: dict[tuple[str, str], dict | None] = {}
_GEO_PREFERRED = ("PPLC", "PPLA", "PPLA2", "PPLA3", "PPL")


def pick_place(results: list[dict]) -> dict | None:
    """The city itself among geocoding hits: populated-place features (PPLC/PPLA/PPL), the largest population."""
    populated = [r for r in results if str(r.get("feature_code", "")).startswith("PPL")]
    pool = populated or results
    if not pool:
        return None
    return max(pool, key=lambda r: r.get("population") or 0)


async def geocode(place: str, client, language: str) -> dict | None:
    """Open-Meteo's keyless geocoder: {lat, lon, label 'name, admin1, country', tz}; None when it cannot say (2.5 s cap: the geocoder answers in about 1.2 s from the test host, and the 4 s provider deadline has to hold geocode + wttr,
    answers kept in memory). wttr.in's own lookup puts Tokyo on an island and 深圳 in Hong Kong."""
    key = (place.casefold(), language)
    if key in _geo_cache:
        return _geo_cache[key]
    # The geocoder matches names per language and knows 台北市 but not 台北, 台中市 only in ja: ask the bare name and the
    # name with 市 in zh and ja at once, then pick over all hits.
    if language == "en":
        asks = [(place, "en")]
    else:
        names = [place] if place[-1] in "市縣县区區都府" else [place, place + "市"]
        asks = [(n, lang) for n in names for lang in ("zh", "ja")]

    async def one(name: str, lang: str) -> list[dict]:
        r = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": name, "count": 5, "language": lang, "format": "json"},
            headers={"User-Agent": _UA},
        )
        return (r.json().get("results") or []) if r.status_code == 200 else []

    try:
        async with asyncio.timeout(2.5):
            hits = await asyncio.gather(*(one(n, lang) for n, lang in asks))
    except (TimeoutError, httpx.HTTPError, ValueError):
        return None  # not cached: a slow moment must not stick
    best = pick_place([h for group in hits for h in group])
    out = None
    if best and "latitude" in best and "longitude" in best:
        label = ", ".join(
            dict.fromkeys(
                x
                for x in (
                    best.get("name"),
                    str(best.get("admin1") or "").split(" or ")[0].strip(),
                    best.get("country"),
                )
                if x
            )
        )
        out = {
            "lat": round(best["latitude"], 4),
            "lon": round(best["longitude"], 4),
            "label": label,
            "tz": best.get("timezone", ""),
        }
    if len(_geo_cache) > 512:
        _geo_cache.clear()
    _geo_cache[key] = out
    return out


_WMO = {
    0: "Clear", 1: "Mostly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Rime fog", 51: "Light drizzle",
    53: "Drizzle", 55: "Heavy drizzle", 61: "Light rain", 63: "Rain", 65: "Heavy rain", 71: "Light snow", 73: "Snow",
    75: "Heavy snow", 80: "Rain showers", 81: "Rain showers", 82: "Violent rain showers", 95: "Thunderstorm",
    96: "Thunderstorm with hail", 99: "Thunderstorm with hail",
}  # fmt: skip


async def open_meteo_forecast(geo: dict, place: str, lang: str, client) -> SearchResult:
    """The same answer from Open-Meteo's keyless forecast, when wttr.in is down."""
    r = await client.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": geo["lat"],
            "longitude": geo["lon"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            "timezone": "auto",
            "forecast_days": 2,
        },
        headers={"User-Agent": _UA},
    )
    _raise_http(r, "Open-Meteo")
    try:
        d = r.json()
        c, daily = d["current"], d["daily"]
        parts = [
            f"Now in {geo['label']} (looked up: {place}): {c['temperature_2m']}°C (feels {c['apparent_temperature']}°C), "
            f"{_WMO.get(c.get('weather_code'), '')}, humidity {c['relative_humidity_2m']}%, wind {c['wind_speed_10m']} km/h "
            f"(observed {str(c['time']).replace('T', ' ')} local time, {d.get('timezone', '')})."
        ]
        for i, day in enumerate(daily["time"][:2]):
            parts.append(
                f"{day}: {daily['temperature_2m_min'][i]}-{daily['temperature_2m_max'][i]}°C, "
                f"{_WMO.get(daily['weather_code'][i], '')}, chance of rain up to {daily['precipitation_probability_max'][i]}%"
            )
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise SearchError(
            "unavailable", "Open-Meteo returned an unreadable forecast"
        ) from exc
    return SearchResult(
        title=f"{geo['label']} weather today and tomorrow (Open-Meteo)",
        url=f"https://open-meteo.com/en/docs#latitude={geo['lat']}&longitude={geo['lon']}",
        snippet=" ".join(parts),
        page_age=daily["time"][0],
    )


def is_weather(query: str) -> bool:
    return bool(WEATHER.search(query))


def is_news(query: str) -> bool:
    return bool(NEWS.search(query)) and not is_weather(query)


def place_of(query: str) -> str:
    """The place named in a weather question ('' when none): dates, time, question and weather words and possessives
    are removed. 臺 is written 台 so one place has one spelling."""
    q = query.replace("臺", "台")
    q = _DATE.sub(" ", q)
    q = re.sub(r"[\u2019']s\b", " ", q)  # possessive: today's, Taipei's
    q = _CJK.sub(" ", q)
    words = [w for w in re.split(r"[^\w\u3400-\u9fff\u3040-\u30ff]+", q) if w]
    words = [w for w in words if w.lower() not in _EN_NOISE and not w.isdigit()]
    return " ".join(words)


def place_in(text: str, place: str) -> bool:
    """Whether ``text`` names ``place`` (case and 臺/台 insensitive)."""
    norm = lambda x: x.replace("臺", "台").casefold()  # noqa: E731
    return bool(place) and norm(place) in norm(text)


def intent_rows(query: str, rows: list) -> list:
    """Drop the encyclopedia rows that cannot answer a live-data question: for a weather question a Wikipedia row stays only
    when its title names the place, for a news question only when its title and the topic contain each other."""
    if is_weather(query):
        key = place_of(query)
    elif is_news(query):
        key = re.sub(r"\s+", " ", NEWS.sub(" ", query)).strip()
    else:
        return rows

    def keep(r) -> bool:
        if not r.domain.endswith("wikipedia.org"):
            return True
        if is_weather(query):
            return place_in(r.title, key)
        return len(key) >= 2 and (place_in(r.title, key) or place_in(key, r.title))

    return [r for r in rows if keep(r)]


def news_locale(query: str) -> tuple[str, str, str]:
    """(hl, gl, ceid) for a query's script."""
    if _KANA.search(query):
        return "ja", "JP", "JP:ja"
    if _HAN.search(query):
        if _SIMPLIFIED.search(query):
            return "zh-CN", "CN", "CN:zh-Hans"
        return "zh-TW", "TW", "TW:zh-Hant"
    return "en-US", "US", "US:en"


def _desc(c: dict, lang: str) -> str:
    for key in (f"lang_{lang}", "weatherDesc"):
        v = c.get(key)
        if v and isinstance(v, list) and v[0].get("value"):
            return str(v[0]["value"])
    return ""


def zone_clock(tz: str) -> tuple[str, int] | None:
    """(zone name, UTC offset in minutes now) of an IANA zone, else None."""
    if not tz:
        return None
    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo

        off = datetime.now(ZoneInfo(tz)).utcoffset()
    except Exception:
        return None
    return (tz, int(off.total_seconds() // 60)) if off is not None else None


def parse_local_clock(text: str) -> tuple[str, int] | None:
    """(zone name, UTC offset in minutes) from wttr's ``format=%T %Z`` answer ('01:09:32+0800 Asia/Taipei'), else None."""
    m = re.match(r"\s*\d{1,2}:\d{2}(?::\d{2})?([+-])(\d{2})(\d{2})\s+(\S+)", text or "")
    if not m:
        return None
    minutes = int(m.group(2)) * 60 + int(m.group(3))
    return m.group(4), -minutes if m.group(1) == "-" else minutes


def _observed(cur: dict, local: tuple[str, int] | None = None) -> str:
    """The observation time at the place itself: wttr's localObsDateTime, else the UTC time shifted by the place's offset
    (``local``), else the UTC time it reports."""
    if cur.get("localObsDateTime"):
        return f"{cur['localObsDateTime']} local time"
    utc = cur.get("observation_time") or ""
    m = re.match(r"(\d{1,2}):(\d{2})\s*([AP]M)", utc, re.I)
    if not (m and local):
        return f"{utc} UTC"
    hour = int(m.group(1)) % 12 + (12 if m.group(3).upper() == "PM" else 0)
    t = (hour * 60 + int(m.group(2)) + local[1]) % 1440
    clock = f"{t // 60 % 12 or 12:02d}:{t % 60:02d} {'AM' if t < 720 else 'PM'}"
    sign, off = ("-" if local[1] < 0 else "+"), abs(local[1])
    return f"{clock} local time, {local[0]} UTC{sign}{off // 60:02d}:{off % 60:02d}"


def weather_result(
    data: dict,
    place: str,
    lang: str,
    local: tuple[str, int] | None = None,
    label: str = "",
    target: str = "",
) -> SearchResult:
    """One result whose snippet carries now, today and tomorrow, from a wttr.in ``j1`` document."""
    cur = data["current_condition"][0]
    near = (data.get("nearest_area") or [{}])[0]

    def field(key: str) -> str:
        with contextlib.suppress(KeyError, IndexError, TypeError):
            return str(near[key][0]["value"])
        return ""

    area, region, country = field("areaName"), field("region"), field("country")
    resolved = ", ".join(dict.fromkeys(x for x in (area, region, country) if x))
    name = label or resolved or place or "your location"
    days = data.get("weather") or []

    def day(d: dict) -> str:
        hourly = d.get("hourly") or []
        rain = max((int(h.get("chanceofrain", 0)) for h in hourly), default=0)
        noon = hourly[4] if len(hourly) > 4 else (hourly[0] if hourly else {})
        return (
            f"{d.get('date')}: {d.get('mintempC')}-{d.get('maxtempC')}°C, "
            f"{_desc(noon, lang)}, chance of rain up to {rain}%"
        )

    parts = [
        f"Now in {name}{f' (looked up: {place})' if place and place != name else ''}: {cur.get('temp_C')}°C (feels {cur.get('FeelsLikeC')}°C), "
        f"{_desc(cur, lang)}, humidity {cur.get('humidity')}%, wind {cur.get('windspeedKmph')} km/h "
        f"(observed {_observed(cur, local)})."
    ]
    parts += [day(d) for d in days[:2]]
    return SearchResult(
        title=f"{name} weather today and tomorrow (wttr.in)",
        url="https://wttr.in/" + quote(target or place or area),
        snippet=" ".join(parts),
        page_age=days[0].get("date") if days else None,
    )


class WttrIn(SearchProvider):
    name = "wttr_in"
    weight = 3.0
    live = True  # chosen by intent routing: the metasearch waits for it, whatever the grace

    def accepts(self, query: str) -> bool:
        return is_weather(query)

    async def search(
        self, query, *, limit, client, user_location=None, options=None, **kwargs
    ):
        place = place_of(query)
        if not place and user_location:
            place = user_location.get("city") or user_location.get("region") or ""
        if not place:
            return []  # no place named: wttr would answer for this server's IP, so say nothing and let the model ask
        lang = "zh-tw" if _HAN.search(query) and not _SIMPLIFIED.search(query) else "en"
        lang = "zh-cn" if _SIMPLIFIED.search(query) else lang
        geo = await geocode(place, client, geo_language(query))
        target = f"{geo['lat']},{geo['lon']}" if geo else place
        label = geo["label"] if geo else ""
        if label and lang == "zh-tw":
            label = label.translate(_ZH_TW)
        try:
            return [await self._wttr(target, place, lang, label, geo, client)]
        except (SearchError, httpx.HTTPError, ValueError, KeyError, IndexError):
            if not geo:
                raise
        return [await open_meteo_forecast(geo, place, lang, client)]

    @staticmethod
    async def _wttr(target, place, lang, label, geo, client) -> SearchResult:
        url = "https://wttr.in/" + quote(target)
        headers = {"User-Agent": _UA}

        r = await client.get(
            url, params={"format": "j1", "lang": lang}, headers=headers
        )
        _raise_http(r, "wttr.in")
        try:
            return weather_result(
                r.json(),
                place,
                lang,
                zone_clock((geo or {}).get("tz", "")),
                label,
                target,
            )
        except (ValueError, KeyError, IndexError) as exc:
            raise SearchError(
                "unavailable", "wttr.in returned an unreadable forecast"
            ) from exc


_ITEM = re.compile(r"<item>(.*?)</item>", re.S)


def _tag(block: str, tag: str) -> str:
    m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", block, re.S)
    if not m:
        return ""
    t = m.group(1)
    t = re.sub(r"^<!\[CDATA\[(.*)\]\]>$", r"\1", t.strip(), flags=re.S)
    return html.unescape(t)


def parse_news(xml: str, limit: int) -> list[SearchResult]:
    out = []
    for block in _ITEM.findall(xml):
        title, link = _tag(block, "title"), _tag(block, "link")
        if not title or not link.startswith("http"):
            continue
        source = _tag(block, "source")
        date = _tag(block, "pubDate")
        out.append(
            SearchResult(
                title=title,
                url=link,
                snippet=" - ".join(x for x in (source, date) if x) or title,
                page_age=date or None,
            )
        )
        if len(out) >= limit:
            break
    return out


class GoogleNews(SearchProvider):
    name = "google_news"
    live = True
    capabilities = {"content": False, "freshness": True, "domain_filter": False}

    def accepts(self, query: str) -> bool:
        return is_news(query)

    async def search(self, query, *, limit, client, **kwargs):
        hl, gl, ceid = news_locale(query)
        q = re.sub(r"\s+", " ", NEWS.sub(" ", query)).strip() or query
        r = await client.get(
            "https://news.google.com/rss/search",
            params={"q": q, "hl": hl, "gl": gl, "ceid": ceid},
            headers={
                "User-Agent": "YunshuSearch/1.0 (+https://github.com/YuhuanStudio/Yunshu)"
            },
        )
        _raise_http(r, "Google News")
        if "<rss" not in r.text[:2000]:
            raise SearchError(
                "unavailable",
                "Google News did not answer with a feed",
                reason="layout",
                status=r.status_code,
            )
        return parse_news(r.text, limit * 2)


_FIGURE = re.compile(r"\d\s*(?:°|℃|度|°C|°F)")


def needs_page(query: str, rows: list[SearchResult]) -> bool:
    """A weather question whose results carry no temperature: the top page is worth one bounded fetch."""
    if not rows or not is_weather(query):
        return False
    return not any(_FIGURE.search(f"{r.title} {r.snippet}") for r in rows)
