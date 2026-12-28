"""wttr.in weather and Google News RSS in auto metasearch: intent routing, parsing, rank weight, health only when asked."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from yunshu_gateway.server_tools import livedata, metasearch
from yunshu_gateway.server_tools.search import SearchProvider, SearchResult

J1 = {
    "current_condition": [
        {
            "temp_C": "17",
            "FeelsLikeC": "16",
            "humidity": "83",
            "windspeedKmph": "13",
            "observation_time": "11:49 AM",
            "localObsDateTime": "2026-12-15 07:49 PM",
            "weatherDesc": [{"value": "Patchy rain nearby"}],
            "lang_zh-tw": [{"value": "附近有零星降雨"}],
        }
    ],
    "nearest_area": [
        {"areaName": [{"value": "台北市"}], "country": [{"value": "Taiwan"}]}
    ],
    "weather": [
        {
            "date": "2026-12-14",
            "mintempC": "17",
            "maxtempC": "21",
            "hourly": [{"chanceofrain": "56", "weatherDesc": [{"value": "Cloudy"}]}]
            * 8,
        },
        {"date": "2026-12-15", "mintempC": "15", "maxtempC": "19", "hourly": []},
    ],
}
RSS = """<rss><channel><item><title>颱風逼近 &amp; 停班</title><link>https://news.google.com/rss/articles/x1</link>
<pubDate>Mon, 14 Dec 2026 04:00:00 GMT</pubDate><source url="https://cna.com.tw">中央社</source></item>
<item><title>no link</title><link>nolink</link></item></channel></rss>"""


def client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_intent_patterns():
    assert livedata.is_weather("查詢今日台北天氣") and livedata.is_weather(
        "weather in Taipei"
    )
    assert not livedata.is_weather("capital of France")
    assert livedata.is_news("今日新聞 台灣") and livedata.is_news("latest news Taiwan")
    assert not livedata.is_news("台北天氣")  # a weather question is not a news question
    assert not livedata.is_news("python asyncio gather documentation")


@pytest.mark.parametrize(
    "q,place",
    [
        ("查詢今日台北天氣", "台北"),
        ("臺北天氣", "台北"),
        ("weather in Taipei today", "Taipei"),
        ("東京 今日 天気", "東京"),
        ("今天天氣", ""),
    ],
)
def test_place_of(q, place):
    assert livedata.place_of(q) == place


def test_news_locale_follows_script():
    assert livedata.news_locale("今日新聞 台灣") == ("zh-TW", "TW", "TW:zh-Hant")
    assert livedata.news_locale("今天新闻 这个") == ("zh-CN", "CN", "CN:zh-Hans")
    assert livedata.news_locale("ニュース 速報")[0] == "ja"
    assert livedata.news_locale("latest news")[2] == "US:en"


def test_wttr_result_carries_conditions_and_forecast():
    seen = {}

    def handler(req: httpx.Request):
        if "geocoding" in req.url.host:
            return httpx.Response(200, json={})
        seen["url"], seen["q"] = str(req.url), dict(req.url.params)
        return httpx.Response(200, json=J1)

    async def go():
        async with client(handler) as c:
            return await livedata.WttrIn().search("查詢今日台北天氣", limit=5, client=c)

    rows = asyncio.run(go())
    assert (
        seen["q"] == {"format": "j1", "lang": "zh-tw"}
        and "%E5%8F%B0%E5%8C%97" in seen["url"]
    )
    r = rows[0]
    assert r.url == "https://wttr.in/%E5%8F%B0%E5%8C%97" and "台北" in r.title
    assert "17°C" in r.snippet and "附近有零星降雨" in r.snippet
    assert (
        "2026-12-14: 17-21°C" in r.snippet
        and "up to 56%" in r.snippet
        and "2026-12-15" in r.snippet
    )


def test_news_parse():
    rows = livedata.parse_news(RSS, 10)
    assert len(rows) == 1 and rows[0].title == "颱風逼近 & 停班"
    assert "中央社" in rows[0].snippet and rows[0].page_age.startswith("Mon, 14 Dec")


def test_google_news_request_locale():
    seen = {}

    def handler(req):
        seen.update(dict(req.url.params))
        return httpx.Response(200, text=RSS)

    async def go():
        async with client(handler) as c:
            return await livedata.GoogleNews().search(
                "今日新聞 台灣", limit=5, client=c
            )

    assert asyncio.run(go())
    assert (
        seen["hl"] == "zh-TW"
        and seen["gl"] == "TW"
        and seen["ceid"] == "TW:zh-Hant"
        and "台灣" in seen["q"]
    )


class Fake(SearchProvider):
    def __init__(self, name, rows, accepts=True, weight=1.0):
        self.name, self._rows, self._accepts, self.weight, self.calls = (
            name,
            rows,
            accepts,
            weight,
            0,
        )

    def accepts(self, q):
        return self._accepts

    async def search(self, query, *, limit, client, **kw):
        self.calls += 1
        return self._rows


def test_metasearch_skips_non_matching_sources_without_charging_health(monkeypatch):
    monkeypatch.setattr(metasearch, "_health", {})
    monkeypatch.setattr(metasearch, "save_health", lambda: None)
    general = Fake(
        "gen",
        [
            SearchResult("A", "https://a.example/1"),
            SearchResult("B", "https://b.example/1"),
        ],
    )
    weather = Fake("w", [SearchResult("W", "https://wttr.in/x")], weight=3.0)
    other = Fake("n", [SearchResult("N", "https://n.example")], accepts=False)

    async def go(q):
        async with httpx.AsyncClient() as c:
            return await metasearch.Metasearch([general, weather, other]).search(
                q, limit=5, client=c
            )

    rows = asyncio.run(go("台北天氣"))
    assert (
        rows[0].url == "https://wttr.in/x"
    )  # the weighted live source leads the fused list
    assert other.calls == 0 and not any(k.startswith("n:") for k in metasearch._health)


def test_needs_page_only_for_weather_without_a_figure():
    plain = [SearchResult("Taipei", "https://x", "capital city")]
    warm = [SearchResult("Taipei", "https://x", "now 26°C")]
    assert livedata.needs_page("台北天氣", plain)
    assert not livedata.needs_page("台北天氣", warm)
    assert not livedata.needs_page("capital of France", plain)
    assert not livedata.needs_page("台北天氣", [])


def test_stock_and_today_wording_routes_to_news():
    for q in (
        "NVIDIA stock price today",
        "台積電 股價",
        "今天 最新 消息",
        "latest Taiwan news",
    ):
        assert livedata.is_news(q), q
    assert not livedata.is_news("台北今天天氣")


PHRASINGS = [
    ("today's weather in Taipei", "Taipei"),
    ("台北 今天 天氣 預報", "台北"),
    ("台北市天氣 12月15日", "台北市"),
    ("台北今天會下雨嗎", "台北"),
    ("查詢今日台北天氣", "台北"),
    ("臺北今天天氣如何", "台北"),
    ("台北明天會不會下雨", "台北"),
    ("請問高雄現在天氣怎麼樣", "高雄"),
    ("上海天气怎么样", "上海"),
    ("北京今天天气预报", "北京"),
    ("深圳明天会下雨吗", "深圳"),
    ("天津气温", "天津"),
    ("東京今日の天気は?", "東京"),
    ("大阪 明日 天気予報", "大阪"),
    ("weather in Tokyo", "Tokyo"),
    ("Taipei weather", "Taipei"),
    ("what's the weather like in Paris", "Paris"),
    ("how is the weather in New York City tomorrow", "New York City"),
    ("will it rain in London tomorrow?", "London"),
    ("weather forecast for Berlin Dec 15", "Berlin"),
    ("Seoul weather 2026-12-15", "Seoul"),
    ("What's the forecast for Taipei's weather this weekend?", "Taipei"),
    ("temperature in Hsinchu right now", "Hsinchu"),
    ("15 December weather Sydney", "Sydney"),
    ("台中本週天氣預報", "台中"),
    ("台南 2026年12月15日 氣溫", "台南"),
    ("Taipei 12/15 forecast", "Taipei"),
    ("今天天氣", ""),
    ("天氣怎麼樣", ""),
    ("what's the weather today?", ""),
    ("今日の天気", ""),
]


@pytest.mark.parametrize("q,place", PHRASINGS)
def test_place_of_phrasings(q, place):
    assert livedata.is_weather(q), q
    assert livedata.place_of(q) == place


def test_taipei_forms_are_one_place():
    assert livedata.place_in("臺北市 - 維基百科", "台北")
    assert livedata.place_in("Taipei", "taipei")


def test_no_place_means_no_wttr_row():
    def handler(req):
        raise AssertionError("wttr must not be asked without a place")

    async def go(location):
        async with client(handler) as c:
            return await livedata.WttrIn().search(
                "今天天氣", limit=5, client=c, user_location=location
            )

    assert asyncio.run(go(None)) == []


def test_snippet_names_resolved_area_and_local_time():
    r = livedata.weather_result(J1, "Taipei", "en")
    assert "Now in 台北市, Taiwan (looked up: Taipei)" in r.snippet
    assert "observed 2026-12-15 07:49 PM local time" in r.snippet
    # no localObsDateTime (wttr omits it): the UTC time moves to the place's own clock
    j = {**J1, "current_condition": [{**J1["current_condition"][0]}]}
    del j["current_condition"][0]["localObsDateTime"]
    j["current_condition"][0]["observation_time"] = "05:02 PM"
    j["nearest_area"] = [
        {
            "areaName": [{"value": "Chiupokou"}],
            "region": [{"value": "T'ai-pei"}],
            "country": [{"value": "Taiwan"}],
        }
    ]
    r2 = livedata.weather_result(
        j, "台北", "en", livedata.parse_local_clock("01:09:32+0800 Asia/Taipei")
    )
    assert "Now in Chiupokou, T'ai-pei, Taiwan (looked up: 台北)" in r2.snippet
    assert "observed 01:02 AM local time, Asia/Taipei UTC+08:00" in r2.snippet
    assert "05:02 PM UTC" in livedata.weather_result(j, "台北", "en").snippet
    assert livedata.parse_local_clock("garbage") is None
    assert "UTC" not in r.snippet
    assert r.title.startswith("台北市, Taiwan weather")


def test_wikipedia_noise_is_dropped_for_weather_and_news():
    wiki = lambda t: SearchResult(t, "https://zh.wikipedia.org/wiki/x")  # noqa: E731
    other = SearchResult("Weather", "https://wttr.in/Taipei")
    rows = [wiki("台視"), wiki("臺北市"), other, wiki("某小說")]
    kept = livedata.intent_rows("查詢今日台北天氣", rows)
    assert [r.title for r in kept] == ["臺北市", "Weather"]
    news = [wiki("輝達"), wiki("颱風"), SearchResult("n", "https://cna.com.tw/a")]
    assert [r.title for r in livedata.intent_rows("輝達 最新消息", news)] == [
        "輝達",
        "n",
    ]
    assert livedata.intent_rows("capital of France", rows) == rows
    # a weather question without a place keeps no encyclopedia row
    assert livedata.intent_rows("今天天氣", rows) == [other]


class Slow(Fake):
    async def search(self, query, *, limit, client, **kw):
        self.calls += 1
        await asyncio.sleep(10)
        return self._rows


def test_every_asked_provider_timing_out_is_unavailable_never_empty(monkeypatch):
    from yunshu_engine import settings as st
    from yunshu_gateway.server_tools.search import SearchError

    monkeypatch.setattr(metasearch, "_health", {})
    monkeypatch.setattr(metasearch, "save_health", lambda: None)
    real = st.get
    monkeypatch.setattr(
        metasearch.settings,
        "get",
        lambda k, *a: (
            0.05 if k == "YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT" else real(k, *a)
        ),
    )
    a, b = Slow("a", []), Slow("b", [])
    skipped = Fake("c", [], accepts=False)

    async def go():
        async with httpx.AsyncClient() as c:
            return await metasearch.Metasearch([a, b, skipped]).search(
                "台北天氣", limit=5, client=c, options={"serp_grace": 0.4}
            )

    with pytest.raises(SearchError) as e:
        asyncio.run(go())
    assert e.value.code == "unavailable" and a.calls == 2 and b.calls == 2


def test_one_round_failing_then_rows_is_retried(monkeypatch):
    monkeypatch.setattr(metasearch, "_health", {})
    monkeypatch.setattr(metasearch, "save_health", lambda: None)

    class Flaky(Fake):
        async def search(self, query, *, limit, client, **kw):
            self.calls += 1
            if self.calls == 1:
                raise httpx.ConnectTimeout("t")
            return self._rows

    f = Flaky("f", [SearchResult("A", "https://a.example/1")])

    async def go():
        async with httpx.AsyncClient() as c:
            return await metasearch.Metasearch([f]).search("q", limit=5, client=c)

    assert [r.url for r in asyncio.run(go())] == ["https://a.example/1"]


def test_genuinely_empty_results_stay_an_empty_success(monkeypatch):
    monkeypatch.setattr(metasearch, "_health", {})
    monkeypatch.setattr(metasearch, "save_health", lambda: None)

    async def go():
        async with httpx.AsyncClient() as c:
            return await metasearch.Metasearch([Fake("e", [])]).search(
                "q", limit=5, client=c
            )

    assert asyncio.run(go()) == []


GEO = {
    "results": [
        {"name": "Tokyo", "latitude": 35.6895, "longitude": 139.69171, "feature_code": "PPLC",
         "population": 8336599, "admin1": "Tokyo", "country": "Japan", "timezone": "Asia/Tokyo"},
        {"name": "Tokyo Mountain", "latitude": 1.0, "longitude": 2.0, "feature_code": "MT", "population": 0},
        {"name": "Tokyo", "latitude": 9.0, "longitude": 9.0, "feature_code": "PPL", "population": 100},
    ]
}  # fmt: skip


def test_pick_place_takes_the_big_populated_place():
    best = livedata.pick_place(GEO["results"])
    assert (best["latitude"], best["population"]) == (35.6895, 8336599)
    assert livedata.pick_place([]) is None


def test_geocode_then_wttr_by_coordinates_and_cache(monkeypatch):
    monkeypatch.setattr(livedata, "_geo_cache", {})
    seen = []

    def handler(req):
        seen.append(str(req.url))
        if "geocoding" in req.url.host:
            return httpx.Response(200, json=GEO)
        cur = {
            k: v
            for k, v in J1["current_condition"][0].items()
            if k != "localObsDateTime"
        }
        return httpx.Response(200, json={**J1, "current_condition": [cur]})

    async def go():
        async with client(handler) as c:
            a = await livedata.WttrIn().search("東京の天気", limit=5, client=c)
            await livedata.WttrIn().search("東京の天気", limit=5, client=c)
            return a

    r = asyncio.run(go())[0]
    assert (
        any("wttr.in/35.6895%2C139.6917" in u for u in seen)
        and len([u for u in seen if "geocoding" in u]) == 4
    )
    assert "Now in Tokyo, Japan (looked up: 東京)" in r.snippet
    assert (
        "Asia/Tokyo UTC+09:00" in r.snippet
    )  # the zone comes from the geocoder: one wttr request
    assert (
        len([u for u in seen if "wttr.in" in u]) == 2
    )  # two searches, one request each


def test_open_meteo_fallback_when_wttr_is_down(monkeypatch):
    monkeypatch.setattr(livedata, "_geo_cache", {})
    om = {
        "timezone": "Asia/Tokyo",
        "current": {"time": "2026-12-15T10:00", "temperature_2m": 11.2, "apparent_temperature": 9.0,
                    "relative_humidity_2m": 60, "wind_speed_10m": 5.0, "weather_code": 3},
        "daily": {"time": ["2026-12-15", "2026-12-16"], "temperature_2m_min": [6, 7], "temperature_2m_max": [13, 14],
                  "precipitation_probability_max": [10, 20], "weather_code": [3, 61]},
    }  # fmt: skip

    def handler(req):
        if "geocoding" in req.url.host:
            return httpx.Response(200, json=GEO)
        if "wttr.in" in req.url.host:
            return httpx.Response(503)
        return httpx.Response(200, json=om)

    async def go():
        async with client(handler) as c:
            return await livedata.WttrIn().search("weather in Tokyo", limit=5, client=c)

    r = asyncio.run(go())[0]
    assert "11.2°C" in r.snippet and "Overcast" in r.snippet and "Open-Meteo" in r.title


def test_geocode_failure_is_not_cached_and_falls_back_to_the_name(monkeypatch):
    monkeypatch.setattr(livedata, "_geo_cache", {})

    def handler(req):
        if "geocoding" in req.url.host:
            raise httpx.ConnectTimeout("slow")
        return httpx.Response(200, json=J1)

    async def go():
        async with client(handler) as c:
            return await livedata.WttrIn().search("weather in Tokyo", limit=5, client=c)

    assert asyncio.run(go()) and livedata._geo_cache == {}


def test_live_source_is_waited_for_past_the_grace(monkeypatch):
    monkeypatch.setattr(metasearch, "_health", {})
    monkeypatch.setattr(metasearch, "save_health", lambda: None)

    class Later(Fake):
        live = True

        async def search(self, query, *, limit, client, **kw):
            await asyncio.sleep(1.2)
            return self._rows

    wiki = Fake(
        "wikipedia", [SearchResult("Taipei", "https://zh.wikipedia.org/wiki/x")]
    )
    wttr = Later("wttr_in", [SearchResult("W", "https://wttr.in/x")], weight=3.0)

    async def go():
        async with httpx.AsyncClient() as c:
            return await metasearch.Metasearch([wiki, wttr]).search(
                "台北天氣", limit=5, client=c, options={"serp_grace": 0.4}
            )

    rows = asyncio.run(go())
    assert rows[0].url == "https://wttr.in/x" and len(rows) == 2


def test_geocoded_label_has_one_admin_name_and_zh_tw_country(monkeypatch):
    monkeypatch.setattr(livedata, "_geo_cache", {})
    hit = {"name": "台北市", "latitude": 25.05, "longitude": 121.52, "feature_code": "PPLC",
           "population": 7871900, "admin1": "臺灣省 or 台灣省", "country": "台湾", "timezone": "Asia/Taipei"}  # fmt: skip

    def handler(req):
        if "geocoding" in req.url.host:
            return httpx.Response(200, json={"results": [hit]})
        return httpx.Response(200, json=J1)

    async def go(q):
        async with client(handler) as c:
            return await livedata.WttrIn().search(q, limit=5, client=c)

    r = asyncio.run(go("台北天氣"))[0]
    assert "Now in 台北市, 臺灣省, 台灣 (looked up: 台北)" in r.snippet


async def test_a_page_read_for_a_missing_figure_is_kept_with_the_answer(monkeypatch):
    from dataclasses import replace

    from yunshu_gateway.server_tools import search
    from yunshu_gateway.server_tools.research import pipeline

    read = []

    class Provider:
        name = "p"

        async def search(self, query, **kw):
            return [search.SearchResult("台北天氣", "https://example.com/w", "預報")]

    async def enrich(query, rows, **kw):
        read.append(query)
        return [replace(r, snippet="氣溫 21°C") for r in rows]

    search._search_cache.clear()
    monkeypatch.setattr(search, "get_provider", lambda *a, **k: Provider())
    monkeypatch.setattr(pipeline, "enrich", enrich)
    try:
        for _ in range(2):
            _, rows = await search.run_search("台北天氣", limit=3)
            assert rows[0].snippet == "氣溫 21°C"
        assert len(read) == 1
    finally:
        search._search_cache.clear()
