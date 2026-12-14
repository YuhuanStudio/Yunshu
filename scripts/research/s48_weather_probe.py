"""CPU-only real-HTTP probe: the place wttr.in resolves for weather phrasings (no MLX).

    python scripts/research/s48_weather_probe.py OUT.json
"""

import asyncio
import json
import sys

import httpx

from yunshu_gateway.server_tools import livedata

PHRASES = [
    "查詢今日台北天氣",
    "today's weather in Taipei",
    "台北 今天 天氣 預報",
    "台北市天氣 12月15日",
    "台北今天會下雨嗎",
    "臺北明天會不會下雨",
    "高雄現在天氣怎麼樣",
    "上海天气怎么样",
    "北京今天天气预报",
    "深圳明天会下雨吗",
    "東京今日の天気は?",
    "大阪 明日 天気予報",
    "weather in Tokyo",
    "what's the weather like in Paris",
    "will it rain in London tomorrow?",
    "Seoul weather 2026-12-15",
    "台中本週天氣預報",
    "台南 2026年12月15日 氣溫",
    "今天天氣",
    "how is the weather in New York City tomorrow",
]


async def main(out: str) -> None:
    rows = []
    async with httpx.AsyncClient(timeout=20, trust_env=False) as c:
        for q in PHRASES:
            place = livedata.place_of(q)
            rec = {"query": q, "place": place}
            try:
                res = await livedata.WttrIn().search(q, limit=5, client=c)
            except Exception as exc:
                res = []
                rec["error"] = f"{type(exc).__name__}: {exc}"
            if res:
                rec["resolved"] = res[0].snippet.split(":", 1)[0]
                rec["snippet"] = res[0].snippet[:240]
            else:
                rec["resolved"] = "(no wttr row)"
            rows.append(rec)
            print(f"{q!r:48} place={place!r:15} -> {rec['resolved']}", flush=True)
            await asyncio.sleep(1)
    with open(out, "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


asyncio.run(main(sys.argv[1]))
