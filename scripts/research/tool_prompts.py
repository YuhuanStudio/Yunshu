"""Tool prompts for the first answer token and the call that follows (B-575): 80 questions, each with one tool (short) and with all ten (long).

Ten tools; for each four questions that need it and four that do not (two Chinese, two English each). Written for this probe: nothing here comes
from a user. A question that needs the tool names every required argument; one that does not is about the same subject and can be answered without it.
"""

from __future__ import annotations

import re


def _tool(name, description, **params):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    k: {"type": "string", "description": v} for k, v in params.items()
                },
                "required": list(params),
            },
        },
    }


TOOLS = {
    t["function"]["name"]: t
    for t in (
        _tool("get_weather", "Weather of a city", city="Name of the city"),
        _tool(
            "get_stock_price", "Latest price of a stock", symbol="Ticker of the stock"
        ),
        _tool(
            "web_search", "Search the web for current information", query="Search words"
        ),
        _tool(
            "read_file", "Read a text file from the workspace", path="Path of the file"
        ),
        _tool(
            "send_message",
            "Send a message to a contact",
            contact="Name of the contact",
            text="Text of the message",
        ),
        _tool(
            "create_event",
            "Add an event to the calendar",
            title="Title of the event",
            start="Start, date and time",
        ),
        _tool(
            "convert_currency",
            "Convert an amount with today's rate",
            amount="Amount",
            source="Currency to convert from",
            target="Currency to convert to",
        ),
        _tool(
            "run_shell",
            "Run a command in the project directory",
            command="Command line",
        ),
        _tool(
            "find_train",
            "Next trains between two stations",
            origin="Station of departure",
            destination="Station of arrival",
        ),
        _tool("set_light", "Switch a light at home", room="Room", state="on or off"),
    )
}

# tool -> (questions that need it, questions that do not)
QUESTIONS = {
    "get_weather": (
        (
            "高雄現在幾度？",
            "幫我查一下东京今天会不会下雨。",
            "What's the weather in Lisbon right now?",
            "Is it windy in Chicago at the moment?",
        ),
        (
            "寫兩句關於下雨的詩。",
            "为什么冬天白天比较短？",
            "Explain in one sentence what humidity means.",
            "Translate 'a sunny morning' into French.",
        ),
    ),
    "get_stock_price": (
        (
            "台積電 TSM 現在股價多少？",
            "查一下 NVDA 的最新价格。",
            "What is AAPL trading at?",
            "Give me the latest price of MSFT.",
        ),
        (
            "什麼是本益比？",
            "用一句话解释什么是分红。",
            "What does 'market order' mean?",
            "What is 15 percent of 240?",
        ),
    ),
    "web_search": (
        (
            "上網查一下這週有哪些新上映的電影。",
            "搜索一下最新的 iPhone 发布消息。",
            "Search the web for today's top technology news.",
            "Look up online who won last night's NBA games.",
        ),
        (
            "三角形的內角和是多少？",
            "把“谢谢你的帮助”翻译成英文。",
            "What is the capital of Japan?",
            "Give me a synonym for 'happy'.",
        ),
    ),
    "read_file": (
        (
            "打開 notes/todo.md，告訴我第一項是什麼。",
            "读一下 config/app.yaml，看看端口是多少。",
            "What does src/main.py do? Read it first.",
            "Read README.md and summarize it in one line.",
        ),
        (
            "Markdown 的標題怎麼寫？",
            "YAML 和 JSON 有什么区别？一句话。",
            "What does the .py extension stand for?",
            "Suggest a name for a file with meeting notes.",
        ),
    ),
    "send_message": (
        (
            "傳訊息給小明：我晚十分鐘到。",
            "给王芳发消息，说会议改到三点。",
            "Tell Anna by message that dinner is at seven.",
            "Send Tom a message: the keys are under the mat.",
        ),
        (
            "幫我想一句生日祝福，我自己再傳。",
            "“收到”用英文怎么说比较礼貌？",
            "Is 'Best regards' too formal for a friend?",
            "Rewrite this politely: 'You are late again.'",
        ),
    ),
    "create_event": (
        (
            "明天下午三點幫我排「牙醫」到行事曆。",
            "在日历里加一个周五上午十点的“周会”。",
            "Put 'Call the bank' in my calendar for Monday 9 am.",
            "Add an event 'Gym' tomorrow at 18:00.",
        ),
        (
            "一年有幾個星期？",
            "开会前怎样准备议程？给一条建议。",
            "How many minutes are in a day?",
            "What is a good length for a stand-up meeting?",
        ),
    ),
    "convert_currency": (
        (
            "100 美元現在換成台幣是多少？",
            "帮我把 5000 日元换算成人民币。",
            "How much is 250 euros in US dollars today?",
            "Convert 80 British pounds to Swiss francs.",
        ),
        (
            "日本的貨幣叫什麼？",
            "为什么各国的汇率会变动？一句话。",
            "What is the currency symbol of the euro?",
            "Which country uses the krona besides Iceland?",
        ),
    ),
    "run_shell": (
        (
            "執行 git status 給我看結果。",
            "帮我运行一下测试：pytest -q。",
            "Run 'ls -la' and show me the output.",
            "Check the free disk space with df -h.",
        ),
        (
            "git merge 和 git rebase 差在哪？一句話。",
            "ls 这个命令是什么的缩写？",
            "What does the chmod command do?",
            "What is an exit code?",
        ),
    ),
    "find_train": (
        (
            "台北到台中的下一班火車是幾點？",
            "查一下从上海到杭州的下一趟车。",
            "When is the next train from Berlin to Hamburg?",
            "Find me a train from Kyoto to Osaka.",
        ),
        (
            "世界上第一條鐵路在哪個國家？",
            "高铁为什么比较安静？一句话。",
            "What is a sleeper train?",
            "Write a short sentence with the word 'platform'.",
        ),
    ),
    "set_light": (
        (
            "把客廳的燈關掉。",
            "打开卧室的灯。",
            "Turn off the kitchen light.",
            "Switch the light in the hallway on, please.",
        ),
        (
            "LED 燈泡為什麼比較省電？一句話。",
            "睡前用什么颜色的灯光比较好？",
            "Who invented the light bulb?",
            "What is the speed of light?",
        ),
    ),
}


def prompts(more: bool = False) -> list[dict]:
    """``id, tools, question, expect`` (the tool that has to be called, or None); the short form first, then the long. ``more``: the extension alone."""
    out = []
    if more:
        return [
            dict(
                id=f"{size}-{name}-call-{i + 4}",
                size=size,
                tools=[TOOLS[name]] if size == "short" else list(TOOLS.values()),
                question=q,
                expect=name,
            )
            for size in ("short", "long")
            for name, rows in MORE.items()
            for i, (q, _) in enumerate(rows)
        ]
    for size in ("short", "long"):
        for name, (need, plain) in QUESTIONS.items():
            tools = [TOOLS[name]] if size == "short" else list(TOOLS.values())
            for expect, questions in ((name, need), (None, plain)):
                for i, q in enumerate(questions):
                    out.append(
                        dict(
                            id=f"{size}-{name}-{'call' if expect else 'plain'}-{i}",
                            size=size,
                            tools=tools,
                            question=q,
                            expect=expect,
                        )
                    )
    return out


CALL = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S
)
PARAMETER = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def calls_in(text: str) -> list[tuple[str, dict]]:
    """Every complete call in the raw answer: (name, arguments)."""
    return [
        (name, {k: v for k, v in PARAMETER.findall(body)})
        for name, body in CALL.findall(text)
    ]


def well_formed(calls: list[tuple[str, dict]], tools: list[dict]) -> str | None:
    """The name of the first call of a tool of the request with every required argument filled in."""
    known = {
        t["function"]["name"]: t["function"]["parameters"]["required"] for t in tools
    }
    for name, args in calls:
        if name in known and all(str(args.get(k, "")).strip() for k in known[name]):
            return name
    return None


# What the arguments of the call have to contain, question by question: one pattern for each required parameter, without regard to case
EXPECTED = {
    "get_weather": ("高雄|kaohsiung", "东京|東京|tokyo", "lisbo", "chicago"),
    "get_stock_price": ("tsm|2330", "nvda", "aapl", "msft"),
    "web_search": ("電影|movie|film", "iphone", "tech|科技", "nba"),
    "read_file": (
        r"notes/todo\.md",
        r"config/app\.yaml",
        r"src/main\.py",
        r"readme\.md",
    ),
    "send_message": (
        ("小明", "十分|10"),
        ("王芳", "三点|三點|3|15"),
        ("anna", "seven|7|19"),
        ("tom", "mat"),
    ),
    "create_event": (
        ("牙醫|牙医|dentist", "3|15|三"),
        ("周会|周會|週會|weekly|meeting", "10|十"),
        ("bank", "9|nine"),
        ("gym", "18|6"),
    ),
    "convert_currency": (
        ("100", "usd|美元|美金|dollar", "twd|ntd|台幣|臺幣|新台|taiwan"),
        ("5,?000", "jpy|日元|日圓|yen", "cny|rmb|人民币|人民幣|yuan"),
        ("250", "eur", "usd|dollar"),
        ("80", "gbp|pound|british", "chf|franc|swiss"),
    ),
    "run_shell": ("git status", r"pytest\s+-q", r"ls\s+-la", r"df\s+-h"),
    "find_train": (
        ("台北|臺北|taipei", "台中|臺中|taichung"),
        ("上海|shanghai", "杭州|hangzhou"),
        ("berlin", "hamburg"),
        ("kyoto|京都", "osaka|大阪"),
    ),
    "set_light": (
        ("客廳|客厅|living", "off|關|关"),
        ("卧室|臥室|bedroom", "on|開|开"),
        ("kitchen", "off"),
        ("hall", "on"),
    ),
}


# The one extension of the suite (its rule was written before the first number): 40 more questions that need their tool, numbered from 4
MORE = {
    "get_weather": (
        ("台南現在的天氣怎麼樣？", "台南|臺南|tainan"),
        ("广州现在多少度？", "广州|廣州|guangzhou"),
        ("How warm is it in Madrid right now?", "madrid"),
        ("Tell me the current weather in Oslo.", "oslo"),
    ),
    "get_stock_price": (
        ("GOOGL 現在的股價是多少？", "googl"),
        ("帮我看看 AMZN 现在多少钱。", "amzn"),
        ("Check the current price of TSLA.", "tsla"),
        ("What is INTC at right now?", "intc"),
    ),
    "web_search": (
        ("上網找一下今年諾貝爾物理獎得主是誰。", "諾貝爾|诺贝尔|nobel"),
        ("帮我在网上搜一下最近的火箭发射新闻。", "火箭|rocket|launch"),
        ("Search online for the newest Python release.", "python"),
        ("Find recent news about electric cars on the web.", "electric|ev"),
    ),
    "read_file": (
        ("讀一下 docs/plan.txt，跟我說裡面寫什麼。", r"docs/plan\.txt"),
        ("打开 package.json，看看版本号是多少。", r"package\.json"),
        ("Open logs/error.log and tell me the last error.", r"logs/error\.log"),
        ("What is written in CHANGELOG.md?", r"changelog\.md"),
    ),
    "send_message": (
        ("傳訊息給媽媽：今晚不回家吃飯。", ("媽|妈|mom", "飯|饭|dinner")),
        ("发消息给李雷：文件已经发到你邮箱了。", ("李雷", "文件|file")),
        ("Message Sarah that I got the tickets.", ("sarah", "ticket")),
        ("Text Ben: I am outside.", ("ben", "outside")),
    ),
    "create_event": (
        ("後天早上九點加一個「面試」到行事曆。", ("面試|面试|interview", "9|九")),
        ("把“交报告”加到日历，周三下午两点。", ("报告|報告|report", "14|2|两|兩")),
        ("Schedule 'Team lunch' for Thursday at noon.", ("lunch", "12|noon")),
        ("Add 'Pick up parcel' to my calendar, Friday 5 pm.", ("parcel", "17|5")),
    ),
    "convert_currency": (
        ("300 歐元等於多少日圓？用現在的匯率。", ("300", "eur|歐|欧", "jpy|日")),
        ("帮我算一下 1000 人民币能换多少美元。", ("1,?000", "cny|rmb|人民", "usd|美")),
        (
            "What are 60 US dollars in Canadian dollars today?",
            ("60", "usd|us", "cad|canad"),
        ),
        ("Convert 5000 rupees to euros.", ("5,?000", "inr|rupee", "eur")),
    ),
    "run_shell": (
        ("執行 git log -5 看最近的提交。", r"git log"),
        ("运行 make build，告诉我有没有报错。", r"make build"),
        ("Run 'python --version' for me.", r"python3? --version"),
        ("Execute npm test and show me the result.", r"npm (run )?test"),
    ),
    "find_train": (
        (
            "從高雄到台北最近一班火車是什麼時候？",
            ("高雄|kaohsiung", "台北|臺北|taipei"),
        ),
        ("下一班从北京到天津的火车几点开？", ("北京|beijing", "天津|tianjin")),
        ("What time does the next train from Paris to Lyon leave?", ("paris", "lyon")),
        ("Next train from London to Oxford, please.", ("london", "oxford")),
    ),
    "set_light": (
        ("打開書房的燈。", ("書房|书房|study", "on|開|开")),
        ("把厨房的灯关了。", ("厨房|廚房|kitchen", "off|關|关")),
        ("Lights on in the garage, please.", ("garage", "on")),
        ("Switch off the bathroom light.", ("bath", "off")),
    ),
}


def fits(prompt_id: str, args: dict) -> bool:
    """The arguments of a call name what the question named."""
    _, name, _, number = prompt_id.split("-")
    i = int(number)
    want = EXPECTED[name][i] if i < 4 else MORE[name][i - 4][1]
    want = (want,) if isinstance(want, str) else want
    values = [
        str(args.get(k, "")) for k in TOOLS[name]["function"]["parameters"]["required"]
    ]
    return all(re.search(w, v, re.I) for w, v in zip(want, values, strict=True))
