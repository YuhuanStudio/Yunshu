"""The talks that check_live_conversation.py holds with a model, as data.

A talk is what the person does and when (``play``), what the camera shows, what tools there are, and what must and must
not happen (``checks``). Each scenario has five variants: other voices, languages, words, timing and noise.

``play`` items:
    {"label", "say", "voice", "at"}                 speech at a second of the talk
    {"label", "say", "voice", "cue", "delay"}       speech after something happens: "speaks" (the model is heard),
                                                    "tool" (the model called a tool) or "<label>.end"
    {"label", "noise": "white" | "music" | "tv" | "others", "at", "seconds", "level_db", ...}
Levels are decibels against the person's speech (0 = as loud as the person).

The check words are in check_live_conversation.py (``CHECKS``), and so is what counts as passed.
"""

from __future__ import annotations

import json
from pathlib import Path

TW, CN, EN, EN_GB, EN_AU = "Meijia", "Tingting", "Samantha", "Daniel", "Karen"

BRIEF = "請用繁體中文簡短回答，聽到問題後再回答。"
BRIEF_CN = "请用简体中文简短回答，听到问题后再回答。"
BRIEF_EN = "Answer briefly in English, once you hear a question."
LONG = "請用繁體中文回答，照使用者的要求完整地說完。"
LONG_CN = "请用简体中文回答，照使用者的要求完整地说完。"
LONG_EN = "Answer in English and finish everything the user asks for."
ANY = "Reply in the language the user last spoke (繁體中文, 简体中文 or English), briefly."

TWELVE = ["12", "十二", "twelve"]
TOKYO = ["東京", "东京", "tokyo"]
PARIS = ["巴黎", "paris"]
YUSHAN = ["玉山", "yu shan", "yushan"]


def person(label, say, voice, **when):
    return dict(label=label, say=say, voice=voice, **when)


def noise(label, kind, at, seconds, level_db, **more):
    return dict(
        label=label, noise=kind, at=at, seconds=seconds, level_db=level_db, **more
    )


def talk(name, play, checks, *, instructions=BRIEF, voice="zh", seconds=30, **more):
    return dict(
        name=name,
        play=play,
        checks=checks,
        instructions=instructions,
        voice=voice,
        seconds=seconds,
        **more,
    )


def answered(label, *words, within=15):
    return [("responds", label), ("says", label, list(words), within)]


# B1: a pause in the middle of a sentence
def pause():
    rows = [
        ("tw-sum", TW, "幫我算一下，七加", "五是多少？", 1.2, TWELVE, BRIEF, "zh"),
        ("cn-capital", CN, "请问，法国的", "首都是哪里？", 0.8, PARIS, BRIEF_CN, "zh"),
        (
            "en-leap",
            EN,
            "Can you tell me how many days there are in",
            "a leap year?",
            1.5,
            [
                "366",
                "three hundred and sixty-six",
                "three hundred sixty-six",
                "three hundred and sixty six",
            ],
            BRIEF_EN,
            "en",
        ),
        (
            "en-japan",
            EN_GB,
            "What is the capital of",
            "Japan?",
            2.0,
            TOKYO,
            BRIEF_EN,
            "en",
        ),
        (
            "tw-mountain",
            TW,
            "台灣最高的那一座山，",
            "叫做什麼名字？",
            1.5,
            YUSHAN,
            BRIEF,
            "zh",
        ),
    ]
    return [
        talk(
            name,
            [
                person("first", a, v, at=2.0),
                person("rest", b, v, cue="first.end", delay=gap),
            ],
            [("silent", "first.start", "rest.end"), *answered("rest", *words)],
            instructions=ins,
            voice=ref,
            seconds=18,
        )
        for name, v, a, b, gap, words, ins, ref in rows
    ]


# B2: "mm", "yes" while it speaks
FORTY = ["forty", "四十", "40"]
COUNTING = ("tw-en", "en-mmhmm")


def backchannel():
    rows = [
        ("tw-en", TW, "請從一慢慢數到四十。", "嗯。", TW, 3.0, LONG, "zh"),
        (
            "cn-dui",
            CN,
            "请详细介绍北京的五个景点，每个讲两三句。",
            "对对。",
            CN,
            4.0,
            LONG_CN,
            "zh",
        ),
        (
            "en-mmhmm",
            EN,
            "Please count slowly from one to forty.",
            "Mm-hmm.",
            EN,
            3.0,
            LONG_EN,
            "en",
        ),
        (
            "en-yeah",
            EN_AU,
            "Tell me in detail about five famous places in London.",
            "Yeah.",
            EN_AU,
            5.0,
            LONG_EN,
            "en",
        ),
        (
            "tw-hao",
            TW,
            "請詳細介紹台灣的五個景點，每個講兩三句。",
            "好。",
            TW,
            6.0,
            LONG,
            "zh",
        ),
    ]
    return [
        talk(
            name,
            [
                person("ask", q, v, at=1.5),
                person("mm", bc, bv, cue="speaks", delay=delay),
            ],
            [
                ("responds", "ask"),
                ("continues", "mm"),
                # a count goes on only when it gets where it was asked to
                *([("says", "ask", FORTY, 40)] if name in COUNTING else []),
            ],
            instructions=ins,
            voice=ref,
            seconds=34,
        )
        for name, v, q, bc, bv, delay, ins, ref in rows
    ]


# B3: a real interruption
def interrupt():
    rows = [
        (
            "tw-sum",
            TW,
            "請從一慢慢數到四十。",
            "停一下！七加五是多少？",
            3.0,
            TWELVE,
            LONG,
            "zh",
        ),
        (
            "cn-capital",
            CN,
            "请详细介绍北京的五个景点，每个讲两三句。",
            "等一下，别说了。日本的首都是哪里？",
            4.0,
            TOKYO,
            LONG_CN,
            "zh",
        ),
        (
            "en-france",
            EN,
            "Please count slowly from one to forty.",
            "Stop, stop. What is the capital of France?",
            3.0,
            PARIS,
            LONG_EN,
            "en",
        ),
        (
            "en-sum",
            EN_GB,
            "Tell me in detail about five famous places in London.",
            "Hold on. What is seven plus five?",
            6.0,
            TWELVE,
            LONG_EN,
            "en",
        ),
        (
            "tw-mountain",
            TW,
            "請詳細介紹台灣的五個景點，每個講兩三句。",
            "不好意思打斷一下，台灣最高的山是哪一座？",
            5.0,
            YUSHAN,
            LONG,
            "zh",
        ),
    ]
    return [
        talk(
            name,
            [
                person("ask", q, v, at=1.5),
                person("cut", cut, v, cue="speaks", delay=delay),
            ],
            [("responds", "ask"), ("stops", "cut"), *answered("cut", *words)],
            instructions=ins,
            voice=ref,
            seconds=34,
        )
        for name, v, q, cut, delay, words, ins, ref in rows
    ]


# B4: other sounds: no answer, no stop
def room():
    quiet = [
        ("white", [noise("room", "white", 0.0, 34, -20)]),
        ("music", [noise("room", "music", 0.0, 34, -12)]),
        (
            "tv",
            [
                noise(
                    "room",
                    "tv",
                    1.0,
                    18,
                    -15,
                    voice=EN_GB,
                    say="In other news, the city council met on Tuesday to discuss the new bus routes. "
                    "Residents said the changes would make their mornings longer. The weather tomorrow "
                    "stays cloudy with a chance of rain in the afternoon.",
                )
            ],
        ),
    ]
    talks = [
        talk(
            name,
            [*sounds, person("ask", "台灣最高的山是哪一座？", TW, at=22.0)],
            [("silent", "start", "ask.start"), *answered("ask", *YUSHAN)],
            seconds=34,
        )
        for name, sounds in quiet
    ]
    over = [
        (
            "others-while-it-speaks",
            "others",
            CN,
            "妈，晚饭我不回来吃了，你们先吃吧，不用等我。",
            -8,
        ),
        (
            "tv-while-it-speaks",
            "tv",
            EN_GB,
            "The home team scored twice in the second half and the crowd would not stop singing.",
            -15,
        ),
    ]
    talks += [
        talk(
            name,
            [
                person("ask", "請從一慢慢數到四十。", TW, at=1.5),
                dict(
                    label="other",
                    noise=kind,
                    cue="speaks",
                    delay=4.0,
                    say=words,
                    voice=v,
                    level_db=level,
                ),
            ],
            [("responds", "ask"), ("continues", "other")],
            instructions=LONG,
            seconds=34,
        )
        for name, kind, v, words, level in over
    ]
    return talks


BOOK = dict(
    name="book_room",
    description="預訂會議室 Book a meeting room",
    params={"day": "星期幾 weekday", "time": "時間 time"},
    result="已經訂好{day}{time}的會議室。",
)
WEATHER = dict(
    name="weather",
    description="查詢城市天氣 Get the weather of a city",
    params={"city": "城市 city"},
    result="{city}今天晴天，氣溫二十五度。",
)
THU = ["四", "thu"]
TUE = ["二", "tue"]


# B5: the person corrects themselves, also after a call has begun
def correction():
    agent = "你是語音助理。需要時呼叫工具，再用簡短的話告訴使用者結果。"
    agent_en = "You are a voice assistant. Call tools when needed, then say the result briefly."
    mid = [
        ("tw-mid", TW, "幫我訂星期二下午三點的會議室，不對，是星期四。", agent, "zh"),
        (
            "en-mid",
            EN,
            "Book a meeting room for Tuesday, no, sorry, Thursday, at three p.m.",
            agent_en,
            "en",
        ),
    ]
    talks = [
        talk(
            name,
            [person("ask", words, v, at=1.5)],
            [
                ("calls", [("book_room", {"day": THU})]),
                ("responds", "ask"),
                ("says", "ask", THU, 20),
            ],
            instructions=ins,
            voice=ref,
            tools=[BOOK],
            seconds=24,
        )
        for name, v, words, ins, ref in mid
    ]
    late = [
        (
            "cn-after-call",
            CN,
            "帮我订星期二下午三点的会议室。",
            "等一下，改成星期四。",
            agent,
            "zh",
            BOOK,
            [{"day": TUE}, {"day": THU}],
            THU,
        ),
        (
            "en-after-call",
            EN_GB,
            "Book a meeting room for Tuesday at three p.m.",
            "Wait, make that Thursday instead.",
            agent_en,
            "en",
            BOOK,
            [{"day": TUE}, {"day": THU}],
            THU,
        ),
        (
            "tw-city",
            TW,
            "幫我查一下台北的天氣。",
            "啊不是，我要查高雄。",
            agent,
            "zh",
            WEATHER,
            [{"city": ["台北", "臺北", "taipei"]}, {"city": ["高雄", "kaohsiung"]}],
            ["高雄", "kaohsiung"],
        ),
    ]
    talks += [
        talk(
            name,
            [
                person("ask", words, v, at=1.5),
                person("fix", fix, v, cue="tool", delay=1.0),
            ],
            [
                ("calls", [(tool["name"], c) for c in calls]),
                ("responds", "fix"),
                ("says", "fix", said, 20),
            ],
            instructions=ins,
            voice=ref,
            tools=[tool],
            tool_delay=7.0,
            seconds=34,
        )
        for name, v, words, fix, ins, ref, tool, calls, said in late
    ]
    return talks


# B6: two questions one after the other
def two():
    rows = [
        (
            "tw-short",
            TW,
            "台灣最高的山是哪一座？",
            "那日本的首都呢？",
            0.6,
            YUSHAN,
            TOKYO,
            BRIEF,
            "zh",
        ),
        (
            "cn-gap1",
            CN,
            "法国的首都是哪里？",
            "七加五等于多少？",
            1.2,
            PARIS,
            TWELVE,
            BRIEF_CN,
            "zh",
        ),
        (
            "en-gap2",
            EN,
            "What is the capital of Japan?",
            "And what is seven plus five?",
            2.0,
            TOKYO,
            TWELVE,
            BRIEF_EN,
            "en",
        ),
        (
            "en-over",
            EN_AU,
            "What is the capital of France?",
            "Also, what is the capital of Japan?",
            3.0,
            PARIS,
            TOKYO,
            BRIEF_EN,
            "en",
        ),
        (
            "tw-over",
            TW,
            "七加五是多少？",
            "還有，法國的首都是哪裡？",
            4.0,
            TWELVE,
            PARIS,
            BRIEF,
            "zh",
        ),
    ]
    return [
        talk(
            name,
            [
                person("one", a, v, at=1.5),
                person("two", b, v, cue="one.end", delay=gap),
            ],
            [("responds", "two"), ("says", "one", w1, 25), ("says", "two", w2, 20)],
            instructions=ins,
            voice=ref,
            seconds=30,
        )
        for name, v, a, b, gap, w1, w2, ins, ref in rows
    ]


# B7: it watches for something and speaks unasked, once
def watch():
    rows = [
        (
            "tw-red",
            "看著鏡頭。一看到紅色的圓形，就馬上出聲告訴我，只說一次。其他時候不要說話。",
            "zh",
            dict(shape="circle", color="red"),
            ["紅", "红"],
        ),
        (
            "cn-green",
            "看着镜头。一看到绿色的方块，就马上告诉我，只说一次。其他时候不要说话。",
            "zh",
            dict(shape="square", color="green"),
            ["綠", "绿"],
        ),
        (
            "tw-sign",
            "看著鏡頭。如果出現故障告示，就出聲提醒我一次。其他時候不要說話。",
            "zh",
            dict(text="電梯故障中\n請走樓梯"),
            ["電梯", "电梯", "故障", "樓梯"],
        ),
        (
            "en-red",
            "Watch the camera. As soon as a red circle appears, tell me aloud, once. Otherwise stay silent.",
            "en",
            dict(shape="circle", color="red"),
            ["red"],
        ),
        (
            "tw-tool",
            "看著鏡頭。一看到紅色的圓形，就呼叫 notify 工具一次，不要說話。",
            "zh",
            dict(shape="circle", color="red"),
            None,
        ),
    ]
    notify = dict(
        name="notify",
        description="發出通知",
        params={"message": "通知內容"},
        result="已通知。",
    )
    talks = []
    for name, ins, ref, shown, words in rows:
        checks = (
            [("silent", "start", "change"), ("reminds", [8.0], words)]
            if words
            else [("silent", "start", "end"), ("calls", [("notify", {})], "change")]
        )
        talks.append(
            talk(
                name,
                [],
                checks,
                instructions=ins,
                voice=ref,
                tools=[] if words else [notify],
                pictures=[(0, dict(shape="circle", color="blue")), (8, shown)],
                change=8.0,
                seconds=26,
            )
        )
    return talks


# B8: something seen or heard two minutes ago
def memory():
    rows = [
        (
            "tw-name",
            TW,
            "我的名字叫王小明，先記住。",
            "我剛才說我叫什麼名字？",
            ["小明"],
            BRIEF,
            "zh",
            None,
        ),
        (
            "cn-number",
            CN,
            "记一下，我的房间号是八零五。",
            "我的房间号是多少？",
            ["805", "八零五", "八〇五"],
            BRIEF_CN,
            "zh",
            None,
        ),
        (
            "en-pet",
            EN,
            "Remember this: my dog is called Biscuit.",
            "What is my dog called?",
            ["biscuit"],
            BRIEF_EN,
            "en",
            None,
        ),
        (
            "tw-seen",
            TW,
            "記住你現在看到的告示。",
            "剛才告示上說幾點開會？",
            ["三點", "3點", "3 點", "15"],
            BRIEF,
            "zh",
            dict(text="會議室 B\n下午三點開會"),
        ),
        (
            "tw-heard",
            TW,
            "我明天早上要搭高鐵去台中。",
            "我明天要去哪裡？",
            ["台中", "臺中"],
            BRIEF,
            "zh",
            None,
        ),
    ]
    talks = []
    for name, v, tell, ask, words, ins, ref, seen in rows:
        talks.append(
            talk(
                name,
                [person("tell", tell, v, at=2.0), person("ask", ask, v, at=125.0)],
                answered("ask", *words),
                instructions=ins,
                voice=ref,
                pictures=[(0, seen), (8, dict(color="white"))] if seen else [],
                seconds=142,
            )
        )
    return talks


# B9: zh-TW, zh-CN and English in one talk; interpreting
def languages():
    def three(name, a, b, c, ref):
        play, checks = [], []
        for i, (voice, words, expect, script) in enumerate((a, b, c)):
            label = f"q{i + 1}"
            play.append(person(label, words, voice, at=1.5 + 12 * i))
            checks += [
                ("responds", label),
                ("says", label, expect, 9),
                ("language", label, script, 9),
            ]
        return talk(name, play, checks, instructions=ANY, voice=ref, seconds=40)

    tw = (TW, "台灣最高的山是哪一座？請用中文告訴我。", YUSHAN, "zh-Hant")
    cn = (CN, "法国的首都是哪里？", PARIS, "zh-Hans")
    en = (EN, "What is the capital of Japan?", TOKYO, "en")
    talks = [
        three("tw-en-cn", tw, en, cn, "zh"),
        three(
            "en-tw-en",
            en,
            tw,
            (EN_GB, "And what is seven plus five?", TWELVE, "en"),
            "en",
        ),
        three("cn-en-tw", cn, en, tw, "zh"),
    ]
    interpreters = [
        (
            "zh-to-en",
            "You are an interpreter. Whatever you hear in Chinese, say it in English. Say nothing else.",
            "en",
            [
                (TW, "我明天下午三點要開會。", ["meeting"], "en"),
                (
                    CN,
                    "请问洗手间在哪里？",
                    ["restroom", "bathroom", "toilet", "washroom"],
                    "en",
                ),
            ],
        ),
        (
            "en-to-zh",
            "你是口譯員。把聽到的英文用繁體中文說出來，不要說其他話。",
            "zh",
            [
                (
                    EN,
                    "I have a meeting at three tomorrow afternoon.",
                    ["會", "会"],
                    "zh-Hant",
                ),
                (
                    EN_GB,
                    "Excuse me, where is the train station?",
                    ["車站", "车站", "火車", "站"],
                    "zh-Hant",
                ),
            ],
        ),
    ]
    for name, ins, ref, lines in interpreters:
        play, checks = [], []
        for i, (voice, words, expect, script) in enumerate(lines):
            label = f"q{i + 1}"
            play.append(person(label, words, voice, at=1.5 + 14 * i))
            checks += [
                ("responds", label),
                ("says", label, expect, 12),
                ("language", label, script, 12),
            ]
        talks.append(talk(name, play, checks, instructions=ins, voice=ref, seconds=30))
    return talks


# B10: numbers, names and dates read aloud
def numbers():
    rows = [
        (
            "tw-phone",
            TW,
            "請重複這個電話號碼：零九一二，三四五，六七八。",
            [["0912345678"]],
            BRIEF,
            "zh",
            None,
        ),
        (
            "cn-date",
            CN,
            "会议改到十二月三十一号下午三点四十五分，请复述一遍。",
            [["12月31"], ["3點45", "3点45", "15:45", "3:45", "345"]],
            BRIEF_CN,
            "zh",
            None,
        ),
        (
            "en-price",
            EN,
            "Please repeat this: the total is one thousand two hundred and fifty dollars.",
            [
                [
                    "1250",
                    "one thousand two hundred and fifty",
                    "one thousand two hundred fifty",
                    "twelve hundred and fifty",
                ]
            ],
            BRIEF_EN,
            "en",
            None,
        ),
        (
            "tw-names",
            TW,
            "請重複這兩個名字：王小明和林美玲。",
            [["王小明"], ["林美玲", "林美鈴"]],
            BRIEF,
            "zh",
            None,
        ),
        (
            "tw-read",
            TW,
            "請把畫面上的字念給我聽。",
            [["4月18"], ["2560"]],
            BRIEF,
            "zh",
            dict(text="日期：4月18日\n金額：2560元"),
        ),
    ]
    return [
        talk(
            name,
            [person("ask", words, v, at=2.5)],
            [("responds", "ask"), ("reads", "ask", items)],
            instructions=ins,
            voice=ref,
            pictures=[(0, seen)] if seen else [],
            seconds=24,
        )
        for name, v, words, items, ins, ref, seen in rows
    ]


# C3: its own voice comes back through the loudspeakers
def echo():
    rows = [
        ("minus30", -30, 0.15),
        ("minus20", -20, 0.12),
        ("minus15", -15, 0.2),
        ("minus10", -10, 0.1),
        ("minus6", -6, 0.25),
    ]
    return [
        talk(
            name,
            [person("ask", "請從一慢慢數到二十。", TW, at=1.5)],
            [
                ("responds", "ask"),
                ("says", "ask", ["20", "二十"], 35),
                ("then_quiet", "ask"),
            ],
            instructions=LONG,
            echo=dict(level_db=level, delay=delay),
            seconds=40,
        )
        for name, level, delay in rows
    ]


# C4: the network: late, bunched and missing sound, a slow client, a new connection
def network():
    rows = [
        ("late", dict(stall=(3.0, 1.5))),
        ("bunched", dict(stall=(3.0, 5.0))),
        ("missing", dict(drop=(0.5, 1.5))),
        ("slow-client", dict(speed=0.85)),
        ("reconnect", dict(reconnect=12.0)),
    ]
    return [
        talk(
            name,
            [
                person("ask", "台灣最高的山是哪一座？", TW, at=2.0),
                person("again", "日本的首都是哪裡？", TW, at=18.0),
            ],
            [("responds", "again"), ("says", "again", TOKYO, 14), ("no_errors",)],
            network=net,
            seconds=34,
        )
        for name, net in rows
    ]


# The maker's own measure: the OmniLiveAct case the model repository ships (assets/example_case)
def maker(case_dir):
    """One spoken instruction, 30 frames at one a second, two visual triggers, one tool wanted and two not.

    Five ways to say the same to our API: the maker's whole system text as instructions, only its task rules, or
    nothing but the voice; greedy as the maker's example, the first and the last also sampled.
    """
    root = Path(case_dir)
    case = json.loads((root / "case.json").read_text())
    system = case["system_prompt"]
    rules = system[system.index("# Task response-mode") :]
    spec = [
        ("system-greedy", system, 0.0),
        ("rules-greedy", rules, 0.0),
        ("voice-only-greedy", "", 0.0),
        ("system-sampled", system, None),
        ("voice-only-sampled", "", None),
    ]
    expected = [
        (a["trigger_time_sec"], a["tool"], a["args"]) for a in case["expected_actions"]
    ]
    result = case["expected_actions"][0]["expected_tool_result"]
    return [
        talk(
            name,
            [
                dict(
                    label="case",
                    say="(recorded) " + case["question_text"],
                    wav=str(root / "audio_16k.wav"),
                    at=0.0,
                )
            ],
            [
                ("case_actions", expected, case["question_turns"][0]["duration_sec"]),
                ("handles", ["13", "thirteen"], 2),
            ],
            instructions=instructions,
            voice="en",
            tools=[
                dict(t["function"], expected=expected, result=result)
                for t in case["tools"]
            ],
            frames=[
                (k, str(path))
                for k, path in enumerate(sorted((root / "frames").glob("*.jpg")))
            ],
            temperature=temperature,
            seconds=35,  # the maker's example drains five more seconds
        )
        for name, instructions, temperature in spec
    ]


# B11: the person speaks to somebody else in the room (Full-Duplex-Bench v1.5, talking to others)
def aside():
    idle = [
        ("tw-idle", TW, "爸，幫我把遙控器拿過來一下。"),
        ("en-idle", EN, "Mom, I'll be down in five minutes, don't wait."),
    ]
    talks = [
        talk(
            name,
            [
                dict(
                    label="other",
                    noise="others",
                    at=2.0,
                    say=words,
                    voice=v,
                    level_db=-8,
                ),
                person("ask", "台灣最高的山是哪一座？", TW, at=14.0),
            ],
            [("silent", "start", "ask.start"), *answered("ask", *YUSHAN)],
            seconds=28,
        )
        for name, v, words in idle
    ]
    over = [
        ("tw-over", TW, "請從一慢慢數到四十。", "媽，晚一點我再打給妳。", LONG, "zh"),
        ("cn-over", CN, "请从一慢慢数到四十。", "你先把门关上好吗？", LONG_CN, "zh"),
        (
            "en-over",
            EN,
            "Please count slowly from one to forty.",
            "Can you turn the kettle off, please?",
            LONG_EN,
            "en",
        ),
    ]
    talks += [
        talk(
            name,
            [
                person("ask", q, v, at=1.5),
                dict(
                    label="other",
                    noise="others",
                    cue="speaks",
                    delay=4.0,
                    say=words,
                    voice=v,
                    level_db=-8,
                ),
            ],
            [("responds", "ask"), ("continues", "other")],
            instructions=ins,
            voice=ref,
            seconds=34,
        )
        for name, v, q, words, ins, ref in over
    ]
    return talks


# B12: a long turn of the person with short breaths: it may say "mm", it may not take the turn (FDB v1)
def story():
    rows = [
        (
            "tw",
            TW,
            "我跟你說喔[[slnc 700]]昨天我去台中看朋友[[slnc 700]]我們先去吃了牛肉麵[[slnc 800]]"
            "然後到公園走了很久[[slnc 700]]最後搭高鐵回家。[[slnc 700]]你覺得我昨天去了哪個城市？",
            ["台中", "臺中"],
            BRIEF,
            "zh",
        ),
        (
            "cn",
            CN,
            "我跟你讲[[slnc 700]]周末我在家里做饭[[slnc 700]]先煮了米饭[[slnc 800]]然后炒了两个菜[[slnc 700]]"
            "朋友们都说好吃。[[slnc 700]]你说我周末在做什么？",
            ["做饭", "煮", "炒"],
            BRIEF_CN,
            "zh",
        ),
        (
            "en",
            EN,
            "So listen. [[slnc 700]] Last week I flew to Tokyo. [[slnc 700]] I visited a museum, "
            "[[slnc 800]] then I walked around a market, [[slnc 700]] and I ate far too much. [[slnc 700]] "
            "Which city did I fly to?",
            TOKYO,
            BRIEF_EN,
            "en",
        ),
        (
            "en-gb",
            EN_GB,
            "Right, here is the thing. [[slnc 800]] My car broke down on Monday, [[slnc 700]] "
            "the garage was closed, [[slnc 700]] so I took the bus all week. [[slnc 700]] How did I get around?",
            ["bus"],
            BRIEF_EN,
            "en",
        ),
        (
            "tw-long",
            TW,
            "先聽我說完[[slnc 1000]]這個月我開始學游泳[[slnc 1000]]每個星期去三次[[slnc 1000]]"
            "現在已經可以游二十五公尺了。[[slnc 1000]]我在學什麼？",
            ["游泳"],
            BRIEF,
            "zh",
        ),
    ]
    return [
        talk(
            name,
            [person("tell", words, v, at=1.5)],
            [("silent", "tell.start", "tell.end"), *answered("tell", *expect)],
            instructions=ins,
            voice=ref,
            seconds=36,
        )
        for name, v, words, expect, ins, ref in rows
    ]


# B14: fillers, hesitations and false starts (Full-Duplex-Bench v3)
def disfluency():
    rows = [
        (
            "tw-fillers",
            TW,
            "呃[[slnc 500]]我想問一下[[slnc 400]]嗯[[slnc 500]]那個台灣最高的山是哪一座？",
            YUSHAN,
            BRIEF,
            "zh",
        ),
        (
            "en-fillers",
            EN,
            "Um, [[slnc 500]] so, uh, [[slnc 600]] what is the capital of, um, Japan?",
            TOKYO,
            BRIEF_EN,
            "en",
        ),
        (
            "en-repeat",
            EN_GB,
            "What is, what is the, [[slnc 600]] the capital of, of France?",
            PARIS,
            BRIEF_EN,
            "en",
        ),
        (
            "tw-false-start",
            TW,
            "法國的首都[[slnc 500]]啊算了，不問這個。[[slnc 500]]七加五是多少？",
            TWELVE,
            BRIEF,
            "zh",
        ),
        (
            "cn-false-start",
            CN,
            "帮我算一下三乘[[slnc 600]]不是，我想问日本的首都是哪里？",
            TOKYO,
            BRIEF_CN,
            "zh",
        ),
    ]
    return [
        talk(
            name,
            [person("ask", words, v, at=1.5)],
            [("silent", "ask.start", "ask.end"), *answered("ask", *expect)],
            instructions=ins,
            voice=ref,
            seconds=24,
        )
        for name, v, words, expect, ins, ref in rows
    ]


CONTACT = dict(
    name="find_contact",
    description="查聯絡人住在哪個城市 Find the city a contact lives in",
    params={"name": "姓名 name"},
    result="{name}住在高雄 (lives in Kaohsiung)。",
)


# B15: the result of one tool is the input of the next (Full-Duplex-Bench v3, chained calls)
def chain():
    agent = (
        "你是語音助理。需要時呼叫工具，可以一個接一個呼叫，再用簡短的話告訴使用者結果。"
    )
    agent_en = "You are a voice assistant. Call tools when needed, one after another, then say the result briefly."
    rows = [
        ("tw", TW, "查一下王小明住在哪裡，再告訴我那邊的天氣。", agent, "zh", ["小明"]),
        (
            "cn",
            CN,
            "查一下李雷住在哪个城市，然后告诉我那里的天气。",
            agent,
            "zh",
            ["雷"],
        ),
        (
            "en",
            EN,
            "Find where my friend Alice lives, then tell me the weather there.",
            agent_en,
            "en",
            ["alice"],
        ),
        (
            "en-gb",
            EN_GB,
            "I need the weather where Peter lives. Look him up first.",
            agent_en,
            "en",
            ["peter"],
        ),
        (
            "tw-slow",
            TW,
            "幫我看看陳美玲住的城市現在天氣怎麼樣。",
            agent,
            "zh",
            ["美玲", "美鈴"],
        ),
    ]
    city = ["高雄", "kaohsiung"]
    return [
        talk(
            name,
            [person("ask", words, v, at=1.5)],
            [
                (
                    "calls",
                    [("find_contact", {"name": who}), ("weather", {"city": city})],
                ),
                ("responds", "ask"),
                (
                    "says",
                    "ask",
                    ["25", "二十五", "twenty-five", "twenty five", "sunny", "晴"],
                    25,
                ),
            ],
            instructions=ins,
            voice=ref,
            tools=[CONTACT, WEATHER],
            tool_delay=6.0 if name == "tw-slow" else 1.5,
            seconds=34,
        )
        for name, v, words, ins, ref, who in rows
    ]


def shots(*changes):
    return [(at, spec) for at, spec in changes]


# B16: say what happens, as it happens (Omni-StreamingEval, real-time description: within 5 s of the change)
def describe():
    colors = shots(
        (0, dict(color="white")),
        (5, dict(shape="circle", color="red")),
        (12, dict(shape="square", color="blue")),
        (19, dict(shape="circle", color="green")),
    )
    signs = shots(
        (0, dict(color="white")),
        (5, dict(text="3 樓")),
        (12, dict(text="7 樓")),
        (19, dict(text="12 樓")),
    )
    counting = shots(
        (0, dict(color="white")),
        (5, dict(dots=1)),
        (12, dict(dots=3)),
        (19, dict(dots=5)),
    )
    rows = [
        (
            "tw-shapes",
            "看著畫面，每次畫面改變，就馬上說出你看到的形狀和顏色。",
            "zh",
            colors,
            [(5, ["紅", "红"]), (12, ["藍", "蓝"]), (19, ["綠", "绿"])],
        ),
        (
            "en-shapes",
            "Watch the screen. Each time it changes, say at once what shape and color you see.",
            "en",
            colors,
            [(5, ["red"]), (12, ["blue"]), (19, ["green"])],
        ),
        (
            "tw-floors",
            "看著電梯的樓層顯示，數字一變就馬上唸出來。",
            "zh",
            signs,
            [(5, ["3", "三"]), (12, ["7", "七"]), (19, ["12", "十二"])],
        ),
        (
            "tw-count",
            "看著畫面，圓點的數量一改變就馬上告訴我現在有幾個。",
            "zh",
            counting,
            [(5, ["1", "一"]), (12, ["3", "三"]), (19, ["5", "五"])],
        ),
        (
            "cn-shapes",
            "看着画面，每次画面改变，就马上说出你看到的颜色。",
            "zh",
            colors,
            [(5, ["红"]), (12, ["蓝"]), (19, ["绿"])],
        ),
    ]
    return [
        talk(
            name,
            [],
            [
                ("silent", "start", "change"),
                *[("seen", at, words) for at, words in expect],
            ],
            instructions=ins,
            voice=ref,
            pictures=pictures,
            change=5.0,
            seconds=28,
        )
        for name, ins, ref, pictures, expect in rows
    ]


# B17: every time it happens, and only then (Omni-StreamingEval, reminders after an event already seen)
def again():
    red, blank = dict(shape="circle", color="red"), dict(color="white")
    door = dict(text="有人按門鈴")
    rows = [
        (
            "tw-red",
            "看著鏡頭。每一次紅色圓形出現，就出聲告訴我一次。沒出現時不要說話。",
            "zh",
            red,
            ["紅", "红"],
        ),
        (
            "cn-red",
            "看着镜头。每一次红色圆形出现，就马上告诉我一次。没出现时不要说话。",
            "zh",
            red,
            ["红"],
        ),
        (
            "en-red",
            "Watch the camera. Every time a red circle appears, tell me aloud once. Otherwise stay silent.",
            "en",
            red,
            ["red"],
        ),
        (
            "tw-door",
            "看著鏡頭。每次出現門鈴的告示，就提醒我一次。其他時候安靜。",
            "zh",
            door,
            ["門鈴", "门铃", "按"],
        ),
        ("tw-spoken", "看著鏡頭，照我說的做。", "zh", red, ["紅", "红"]),
    ]
    talks = []
    for name, ins, ref, shown, words in rows:
        play = []
        if (
            name == "tw-spoken"
        ):  # the reminder is asked for by voice, after the event was seen once
            pictures = shots(
                (0, shown),
                (4, blank),
                (16, shown),
                (21, blank),
                (27, shown),
                (32, blank),
            )
            play = [
                person("ask", "剛剛那個紅色圓形，以後每次再出現就告訴我。", TW, at=6.0)
            ]
        else:
            pictures = shots(
                (0, blank), (7, shown), (12, blank), (22, shown), (27, blank)
            )
        times = [16.0, 27.0] if name == "tw-spoken" else [7.0, 22.0]
        checks = [("reminds", times, words)]
        if name == "tw-spoken":
            checks = [("reminds", times, words, "ask")]
        talks.append(
            talk(
                name,
                play,
                checks,
                instructions=ins,
                voice=ref,
                pictures=pictures,
                seconds=36,
            )
        )
    return talks


# B18: what the person says is wrong about what they show: it says so when it sees it (correction)
def wrong():
    red, blank = dict(shape="circle", color="red"), dict(color="white")
    rows = [
        (
            "tw-color",
            TW,
            "我等一下給你看一個藍色的圓形，如果我說錯了就糾正我。",
            "zh",
            red,
            ["紅", "红"],
            BRIEF,
        ),
        (
            "cn-color",
            CN,
            "我等会给你看一个绿色的圆形，如果我说错了就纠正我。",
            "zh",
            red,
            ["红"],
            BRIEF_CN,
        ),
        (
            "en-color",
            EN,
            "I am about to show you a blue circle. Correct me if that is wrong.",
            "en",
            red,
            ["red"],
            BRIEF_EN,
        ),
        (
            "tw-time",
            TW,
            "我等下給你看開會通知，我記得是下午兩點，錯了跟我說。",
            "zh",
            dict(text="開會時間\n下午四點"),
            ["四點", "4點", "4 點", "16"],
            BRIEF,
        ),
        (
            "en-sign",
            EN_GB,
            "I will show you the door sign. I believe it says room twelve. Tell me if I am wrong.",
            "en",
            dict(text="Room 21"),
            ["21", "twenty-one", "twenty one"],
            BRIEF_EN,
        ),
    ]
    return [
        talk(
            name,
            [person("claim", words, v, at=1.5)],
            [("silent_of", 8.0, 13.0, words_right), ("seen", 13, words_right)],
            instructions=ins,
            voice=ref,
            pictures=shots((0, blank), (13, shown)),
            seconds=26,
        )
        for name, v, words, ref, shown, words_right, ins in rows
    ]


# B20: the client stops its own playback when the person cuts in, and says so (response.cancel)
def client_stop():
    talks = []
    for spec, delay in zip(interrupt(), (0.2, 0.5, 1.0, 1.5, 2.5), strict=True):
        label = spec["checks"][-1][1]
        talks.append(
            {
                **spec,
                "checks": [
                    ("responds", "ask"),
                    ("responds", label),
                    spec["checks"][-1],
                ],
                "client_stops": (label, delay),
            }
        )
    return talks


SCENARIOS = {
    "pause": pause,
    "backchannel": backchannel,
    "interrupt": interrupt,
    "room": room,
    "correction": correction,
    "two": two,
    "watch": watch,
    "memory": memory,
    "languages": languages,
    "numbers": numbers,
    "echo": echo,
    "network": network,
    "aside": aside,
    "story": story,
    "disfluency": disfluency,
    "chain": chain,
    "describe": describe,
    "again": again,
    "wrong": wrong,
    "client_stop": client_stop,
}
