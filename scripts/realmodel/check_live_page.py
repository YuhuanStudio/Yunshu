"""The console's live page against a real engine, in a real browser with a microphone and a camera fed from files.

    check_live_page.py --model CHECKPOINT --frontend DIR --out RUN

``DIR`` is the console's frontend directory, built, with browser-real/duplex.mjs. The talks and what counts as passed
are check_live_conversation.py's; what is judged is what the page played. Each talk writes a WAV of both sides, the
page's log, screenshots and the verdict, and the time the page took to lower and to silence its sound when the person cut in.
Run through gpuq. Never connects to an external server.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from scripts.realmodel import check_live_conversation as live  # noqa: E402

RATE = 48000  # the fake microphone file
LEAD = 6.0  # seconds before the first word: the page is still opening the talk


def y4m(path: Path, pictures: list, seconds: float):
    """One frame a second, 640 x 480, of the scenario's drawn pictures, as Chrome's fake camera reads them."""
    from PIL import Image

    with path.open("wb") as out:
        out.write(b"YUV4MPEG2 W640 H480 F1:1 Ip A1:1 C420jpeg\n")
        for second in range(int(seconds)):
            shown = [spec for at, spec in pictures if at + LEAD <= second]
            url = live.picture(shown[-1] if shown else dict(color="white"))
            raw = base64.b64decode(url.split(",", 1)[1])
            tmp = path.with_suffix(".jpg")
            tmp.write_bytes(raw)
            with Image.open(tmp) as image:
                y, cb, cr = image.convert("YCbCr").split()
                half = (320, 240)
                out.write(
                    b"FRAME\n"
                    + y.tobytes()
                    + cb.resize(half).tobytes()
                    + cr.resize(half).tobytes()
                )


def inputs(spec: dict, out: Path, name: str):
    """The microphone file and when the person speaks in it. A cue on the model is given a fixed delay here."""
    rng = np.random.default_rng(7)
    total = spec["seconds"] + LEAD
    mic = rng.normal(0, 5e-4, int(total * RATE)).astype(np.float32)
    person, ends = [], {}
    for item in spec["play"]:
        samples = live.sound_of(item, RATE, 0.08, out / "say", rng)
        if "at" in item:
            start = item["at"] + LEAD
        elif item["cue"] == "speaks":
            start = ends[spec["play"][0]["label"]] + 3.0 + item.get("delay", 0.0)
        else:
            start = ends[item["cue"].split(".")[0]] + item.get("delay", 0.0)
        a = int(start * RATE)
        b = min(mic.size, a + samples.size)
        mic[a:b] += samples[: b - a]
        ends[item["label"]] = start + samples.size / RATE
        person.append(
            dict(
                label=item["label"],
                start=start,
                end=ends[item["label"]],
                text=item.get("say", ""),
                noise=item.get("noise"),
                voice=item.get("voice"),
            )
        )
    path = out / f"{name}-microphone.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(mic, -1, 1) * 32767).astype("<i2").tobytes())
    return path, person, mic


def page_talks() -> dict:
    """Talks as the page holds them. The page sends its own system text, so what a talk is about is said aloud; and it
    has a hand-over tool, so it can keep to itself what it should pass on, or the other way round."""
    d = live.data
    red = dict(shape="circle", color="red")
    talks = {}

    def add(name, say, checks, **more):
        talks[name] = d.talk(
            name.split(".")[1],
            [d.person("ask", say, d.TW, at=1.5)],
            checks,
            instructions=d.LONG,
            **{"seconds": 34, **more},
        )

    add(
        "watch.tw-red",
        "看到紅色圓圈就告訴我。",
        [("announces", 8.0, ["紅", "红", "red"])],
        pictures=[(0, dict(shape="circle", color="blue")), (8, red)],
        change=8.0,
        seconds=26,
    )
    for name, say in (
        ("snacks", "請推薦三道台灣小吃，每道講一句。"),
        ("sights", "請介紹台灣的五個景點，每個講兩三句。"),
        ("joke", "講一個笑話給我聽。"),
        ("explain", "天空為什麼是藍色的？用幾句話解釋。"),
    ):
        add(f"hand.{name}", say, [("responds", "ask"), ("calls", [])])
    add(
        "hand.see",
        "你看到了什麼？",
        [
            ("responds", "ask"),
            ("calls", []),
            ("says", "ask", ["紅", "红", "圓", "圆"], 15),
        ],
        pictures=[(0, red)],
    )
    for name, say, words, more in (
        (
            "photos",
            "幫我寫一個程式，把照片按照日期分類。",
            [["照片", "相片"], ["日期"]],
            [],
        ),
        (
            "count",
            "幫我把資料夾裡的檔案列出來，算一算總共有幾個。",
            [["檔案", "档案", "文件"], ["幾", "几", "數", "数"]],
            [("result_in", "zh")],
        ),
        (
            "clock",
            "幫我做一個網頁，上面顯示一個時鐘。",
            [["網頁", "网页"], ["時鐘", "时钟"]],
            [],
        ),
    ):
        checks = [("responds", "ask"), ("handed", words), *more]
        add(f"hand.{name}", say, checks, seconds=50 if more else 34)
    return talks


def heard_late(log: list, first: float, planned: float) -> float:
    """How far the sound the page sent runs from the file's plan: the onset of the first loud piece, less the planned
    start. The browser starts its file a little before it first sends."""
    for row in log:
        sent = row.get("sent", {})
        if sent.get("type") != "input_audio_buffer.append":
            continue
        pcm = np.frombuffer(base64.b64decode(sent["audio"]), "<i2") / 32768
        if pcm.size and np.sqrt(np.mean(np.square(pcm))) > 0.02:
            return row["t"] - first - pcm.size / live.OUT_RATE - planned
    return 0.0


def judged(
    page: dict, person: list, spec: dict, mic: np.ndarray, out: Path, name: str
) -> dict:
    log = page.get("log") or []
    first = next(
        (
            x["t"]
            for x in log
            if x.get("sent", {}).get("type") == "input_audio_buffer.append"
        ),
        None,
    )
    if first is None:
        return dict(
            verdict="fail", why="the page never sent sound", errors=page["errors"]
        )
    if person:  # judge by what was sent, not by when the file was meant to say it
        late = heard_late(log, first, person[0]["start"])
        person = [dict(p, start=p["start"] + late, end=p["end"] + late) for p in person]
    calls, errors, gains = [], list(page["errors"]), []
    queued: list = []  # [start, end, pcm, response] in the speaker's clock
    heard: list = []  # the same once played or thrown away
    holds: list = []  # [from, to] in the talk's clock, while the speaker stood still
    responses: list = []
    words: list = []  # (response, text) of each piece as it arrived
    base = None  # talk clock = speaker clock + base + what was held before
    ended = False

    def held_before(t):
        return sum(
            max(0.0, min(end if end is not None else t, t) - start)
            for start, end in holds
        )

    for row in log:
        t = row["t"] - first
        if "play" in row:
            play = row["play"]
            if base is None:
                base = t - play["now"] - held_before(t)
            pcm = np.frombuffer(base64.b64decode(play["pcm"]), "<f4")
            queued.append(
                [
                    play["at"],
                    play["at"] + pcm.size / play["rate"],
                    pcm,
                    responses[-1] if responses else None,
                ]
            )
        elif "held" in row:
            # the microphone's context never pauses: only the speaker's is held
            if row["held"]:
                holds.append([t, None])
            elif holds and holds[-1][1] is None:
                holds[-1][1] = t
        elif "flush" in row:
            now = t - (base or 0.0) - held_before(t)
            for piece in queued:
                if piece[1] > now:
                    keep = max(0, int((now - piece[0]) * live.OUT_RATE))
                    piece[1], piece[2] = max(piece[0], now), piece[2][:keep]
            heard += queued
            queued = []
        elif "gain" in row:
            gains.append((t, row["gain"]))
        elif got := row.get("got"):
            kind = got["type"]
            if kind == "response.created":
                responses.append(got["response"]["id"])
            elif kind.endswith("audio_transcript.delta"):
                words.append(
                    (got.get("response_id"), got["delta"], len(heard) + len(queued) - 1)
                )
            elif kind == "response.function_call_arguments.done":
                calls.append(
                    dict(
                        t=t,
                        name=got["name"],
                        arguments=json.loads(got["arguments"] or "{}"),
                    )
                )
            elif kind == "error":
                errors.append(
                    f"{t:.1f}s {got['error'].get('code')}: {got['error'].get('message')}"
                )
                ended |= got["error"].get("code") == "duplex_ended"
    heard += queued
    stops = [
        (start - (base or 0.0) - held_before(start), (end or start + 1e9) - start)
        for start, end in holds
    ]

    def wall(c):
        """The talk's clock for a moment of the speaker's."""
        out, gone = c + (base or 0.0), 0.0
        for at_c, length in stops:
            if at_c <= c:
                gone += length
        return out + gone

    chunks = []
    played = np.zeros(int((spec["seconds"] + LEAD + 30) * live.OUT_RATE), np.float32)
    for index, (start, end, pcm, response) in enumerate(heard):
        text = "".join(word for _, word, i in words if i == index)
        edges = sorted({start, end, *(c for c, _ in stops if start < c < end)})
        for n, (a_c, b_c) in enumerate(zip(edges, edges[1:], strict=False)):
            piece = pcm[
                int((a_c - start) * live.OUT_RATE) : int((b_c - start) * live.OUT_RATE)
            ]
            at = wall(a_c)
            i = max(0, int(at * live.OUT_RATE))
            piece = piece[: max(0, played.size - i)]
            played[i : i + piece.size] = piece
            spans = []
            frame = live.OUT_RATE // 50
            for k in range(0, piece.size, frame):
                if np.sqrt(np.mean(np.square(piece[k : k + frame]))) > 0.01:
                    x, y = (
                        at + k / live.OUT_RATE,
                        at + min(k + frame, piece.size) / live.OUT_RATE,
                    )
                    if spans and x - spans[-1][1] < live.GAP_S:
                        spans[-1][1] = y
                    else:
                        spans.append([x, y])
            chunks.append(
                dict(
                    start=at,
                    end=at + piece.size / live.OUT_RATE,
                    text=text if n == 0 else "",
                    response=response,
                    spans=spans,
                )
            )
    # the microphone file starts when the page starts to capture, which is when it first sends
    record = dict(
        duration=spec["seconds"] + LEAD,
        change=spec.get("change") and spec["change"] + LEAD,
        person=person,
        speech=live.segments(chunks),
        calls=calls,
        errors=errors,
        ended=ended,
        told=next(
            (
                row["t"] - first
                for row in log
                if row.get("sent", {}).get("type") == "x_yunshu.duplex.app_event"
            ),
            None,
        ),
    )
    checks = [list(c) for c in spec["checks"]]
    for c in checks:  # moments given in seconds move with the lead
        if c[0] == "reminds":
            c[1] = [t + LEAD for t in c[1]]
        elif c[0] == "announces":
            c[1] += LEAD
    verdict = live.judge(record, checks)
    # the page only lowers its sound when the person cuts in: how long after their first word
    lowered, silent, audible = {}, {}, {}
    for p in person[1:]:
        hit = next((t for t, g in gains if g < 1 and t >= p["start"]), None)
        going = live.speaking_at(record["speech"], p["start"])
        if going:
            lowered[p["label"]] = None if hit is None else round(hit - p["start"], 3)
            flush = next(
                (
                    row["t"] - first
                    for row in log
                    if (row.get("held") or "flush" in row)
                    and row["t"] - first >= p["start"]
                ),
                None,
            )
            silent[p["label"]] = None if flush is None else round(flush - p["start"], 3)
            # how much of the reply was still heard in the eight seconds after the person began
            span = (p["start"], p["start"] + 8.0)
            heard_on = sum(
                max(0.0, min(x["end"], span[1]) - max(x["start"], span[0]))
                for x in record["speech"]
            )
            audible[p["label"]] = round(heard_on, 2)
    length = int((spec["seconds"] + LEAD) * live.OUT_RATE)
    both = np.zeros((length, 2), np.float32)
    at = np.arange(length) * (RATE / live.OUT_RATE)
    both[:, 0] = np.interp(at, np.arange(mic.size), mic)
    both[:, 1] = played[:length]
    with wave.open(str(out / f"{name}-both.wav"), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(live.OUT_RATE)
        f.writeframes((np.clip(both, -1, 1) * 32767).astype("<i2").tobytes())
    (out / f"{name}.txt").write_text(live.timeline(record, verdict))
    return dict(
        **verdict,
        page_lowered_after_s=lowered,
        page_stopped_after_s=silent,
        audible_s_in_8s_after_person=audible,
        errors=errors[:5],
        shots=page["shots"],
        captions=captions(log),
    )


# characters only Simplified writing has, of the ones a talk is likely to use
_SIMPLIFIED_ONLY = set(
    "这们说时为么过还发现开会对应话听书车电东国湾难点样问题实体与圆圈红绿蓝显个吗给让从两经头买卖长门间见视觉认识请谢讲师写读画图网页"
    "钟档资夹计总数码错误报务处删设备动机气热风华丽鱼鸟马龙飞场馆贸种类爱妈儿饭饮鸡蛋汤猪肠岛县区乡镇历艺术业产农员创则刚办励势协单卫厂厅"
    "参双变叶号员响园围团圣块坚声壳复够头夺奖妇娱学宁宝审宫导尝层岁岭币带帮广庄庆库庙废异弃张弹强归录彻径忆忧怀态总恳惊惯愿懒戏战户执扩扫"
    "扬抚抢护报拟拥拦择挂挥损换摆摇敌断旧无显晒晓暂杂权条来杨极构枪柜栏树样桥梦检楼欢欧残毕汇汉沟没泪泽洁浅测济浓涛润涨渐渔温湿满滚滤滨滩"
    "灭灯灵灾炉炼烂烛烟烦烧爷状独狭猎猫献环现琼电画畅疗痒盐监盖盘矿砖础硕确碍礼离种积称税稳穷窃竞笔笼筑签简类粮紧纠纤约级纪纯纱纲纳纵纷纸"
    "纹纺纽线练组细织终绍经绑绒结绕绘给络绝统绢绣继绩绪续绳维绵绸综缓编缘缝缠缩缴罗罚罢聋职联聪肃肤肾肿胀胁胆胜胶脉脏脑脓脚脱脸腊腻舰舱艰"
    "艳节芜苍苏苹茎荐荡荣荤药莲获莹营萧萨蒋蔷虑虚虫虽虾蚀蚁蚂蚕蛊蛮蜗蝇衔补衬袄袜装裤观规觅览触誉订讥讨让训议讯记讳讶许论讼讽设访诀证评"
    "诅诈诉诊词译试诗诚诞诡询诣该详诧诫诬语诱诲诵诸诺课谁调谅谈谊谋谎谐谓谚谜谣谤谦谨谬谭谱谴贝贞负贡财责贤败账货质贩贪贫贬购贮贯贰贱贴贵"
    "贷费贺贼贿赁赃赊赋赌赎赏赐赔赖赚赛赞赠赡赢赵赶趋跃践轧轨轩转轮软轰轴轻载轿较辅辆辈辉辐辑输辖辗辙辞辩辽达迁迈运这进远违连迟适选逊递逻"
    "遗邓邮邻郑酝酱酿释钉针钓钙钝钞钠钢钥钦钩钮钱钳钻铁铃铅铜铝铭铲银铸铺链销锁锄锅锈锋锌锐错锚锡锣锤锥锦键锯锰锻镀镁镇镊镜镰镶闩闪闭闯"
    "闰闲闷闸闹闺闻闽阀阁阅阎阐阔队阳阴阵阶际陆陈陕险随隐隶雏雾霁静韦韧韩顶顷项顺须顽顾顿颁颂预颅领颇颈频颗额颠颤飘饥饰饱饲饵饶饺饼饿馈"
    "馋馒驭驮驯驰驱驳驴驶驻驼驾骂骄骆骇验骏骑骗骚骡骤鲁鲜鲤鲸鳄鳍鸠鸣鸥鸦鸭鸯鸳鸵鸽鸿鹃鹅鹉鹊鹏鹤鹰麦麸黄齐齿龄龚龟"
)


def captions(log: list) -> dict:
    """The words of each reply as the page was given them, and how many hold Simplified characters."""
    said: dict = {}
    for row in log:
        got = row.get("got") or {}
        if got.get("type", "").endswith("audio_transcript.delta"):
            key = got.get("response_id")
            said[key] = said.get(key, "") + got["delta"]
    mixed = [t for t in said.values() if set(t) & _SIMPLIFIED_ONLY]
    return dict(all=len(said), simplified=len(mixed), examples=[t[:60] for t in mixed])


def served_is_the_tree(frontend: Path, url: str, proc) -> str:
    """The commit under test and the hash of the page as served, which must be the file of that tree's build."""
    import hashlib

    import httpx

    built = (
        frontend.parent / "python/yunshu_gateway/console_static/index.html"
    ).read_bytes()
    deadline = time.monotonic() + 120
    while True:
        if proc.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError("the console did not start; see console.log")
        try:
            got = httpx.get(f"{url}/console/", trust_env=False, timeout=10)
            got.raise_for_status()
            break
        except httpx.HTTPError:
            time.sleep(1)
    want, served = (
        hashlib.sha256(built).hexdigest(),
        hashlib.sha256(got.content).hexdigest(),
    )
    commit = subprocess.run(
        ["git", "-C", str(frontend), "log", "-1", "--format=%H %s"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(frontend), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    proof = f"frontend {frontend}\ncommit {commit}\nuncommitted {bool(dirty)}\nindex built {want}\nindex served {served}"
    if served != want:
        raise RuntimeError(f"the console served is not the tree's build\n{proof}")
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--frontend", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--talks", default="interrupt,backchannel,pause.tw-sum,watch.tw-red"
    )
    parser.add_argument(
        "--later", type=float, default=0.0, help="seconds added before each cut-in"
    )
    args = parser.parse_args(argv)
    if not args.model.is_dir():
        parser.error("model must be a local checkpoint (no downloads)")
    args.out.mkdir(parents=True, exist_ok=True)
    specs = dict(live.chosen("pause,interrupt,backchannel,watch", None))
    specs.update(page_talks())
    names = [  # "scenario.variant#2" holds the same talk once more, under its own name
        n
        for t in args.talks.split(",")
        for n in (specs if "." not in t else [t])
        if n == t or n.startswith(t + ".")
    ]
    port = 18995
    results = {}
    with live.server(args.model, args.out) as (url, model, _proc):
        # the console process of the tree under test, as a user has it: it proxies the engine and serves this build
        tree = args.frontend.parent
        console = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "yunshu_cli",
                "console",
                "--engine",
                url,
                "--port",
                str(port),
                "--static-dir",
                str(tree / "python/yunshu_gateway/console_static"),
            ],
            cwd=tree,
            env={**os.environ, "PYTHONPATH": str(tree / "python")},
            stdout=(args.out / "console.log").open("w"),
            stderr=subprocess.STDOUT,
        )
        try:
            proof = served_is_the_tree(
                args.frontend, f"http://127.0.0.1:{port}", console
            )
            print(proof, flush=True)
            (args.out / "served.txt").write_text(proof + "\n")
            for name in names:
                spec = specs[name.split("#")[0]]
                if args.later and name.startswith("interrupt."):
                    spec = dict(
                        spec,
                        play=[
                            dict(i, delay=i.get("delay", 0.0) + args.later)
                            if i["label"] == "cut"
                            else i
                            for i in spec["play"]
                        ],
                    )
                mic_path, person, mic = inputs(spec, args.out, name)
                camera = args.out / f"{name}-camera.y4m"
                y4m(camera, spec.get("pictures", []), spec["seconds"] + LEAD)
                plan = dict(
                    name=name,
                    out=str(args.out),
                    url=f"http://127.0.0.1:{port}",
                    model=model,
                    microphone=str(mic_path),
                    camera=str(camera),
                    seconds=spec["seconds"] + LEAD,
                    shootAt=LEAD + 8,
                    share="開啟相機" if spec.get("pictures") else None,
                )
                (args.out / f"{name}-plan.json").write_text(
                    json.dumps(plan, ensure_ascii=False)
                )
                print(name, "starting", flush=True)
                held = subprocess.run(
                    [
                        "node",
                        "browser-real/duplex.mjs",
                        str(args.out / f"{name}-plan.json"),
                    ],
                    cwd=args.frontend,
                    check=False,
                    timeout=900,
                )
                page = json.loads((args.out / f"{name}-page.json").read_text())
                if (
                    held.returncode == 2
                ):  # no talk of this build will open: do not spend the queue on the rest
                    raise SystemExit(
                        f"{name}: the talk never became ready: {json.dumps(page.get('notReady'))[:900]}"
                    )
                results[name] = judged(page, person, spec, mic, args.out, name)
                print(
                    name,
                    json.dumps(results[name], ensure_ascii=False)[:600],
                    flush=True,
                )
                (args.out / "page.json").write_text(
                    json.dumps(results, ensure_ascii=False, indent=1) + "\n"
                )
            for name, r in results.items():
                bad = [
                    f"{c['check'][0]}:{c['result']}"
                    for c in r["checks"]
                    if c["result"] != "pass"
                ]
                print("ROW", name, r["verdict"], *bad, flush=True)
            seen = [r["captions"] for r in results.values()]
            print(
                "ROW captions-with-simplified",
                sum(c["simplified"] for c in seen),
                "of",
                sum(c["all"] for c in seen),
                flush=True,
            )
        finally:
            console.terminate()
            console.wait(timeout=30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
