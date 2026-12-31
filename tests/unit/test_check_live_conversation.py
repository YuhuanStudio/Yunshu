"""The judge of the live-talk check, on talks written by hand: a good one, a bad one, a silent one."""

import pytest
from scripts.realmodel import check_live_conversation as live


def person(label, start, end):
    return dict(label=label, start=start, end=end, text=label, noise=None, voice=None)


def test_the_page_is_judged_from_when_its_sound_left():
    import base64

    import numpy as np
    from scripts.realmodel import check_live_page as page

    def sent(t, level):
        pcm = np.full(2400, level * 32767, np.int16).tobytes()
        audio = base64.b64encode(pcm).decode()
        return dict(t=t, sent=dict(type="input_audio_buffer.append", audio=audio))

    log = [sent(10.0, 0.0), sent(16.6, 0.0), sent(17.0, 0.2)]
    # planned at 7.5 s of the file, sent from 0.1 s before the append at 7.0 s
    assert page.heard_late(log, 10.0, 7.5) == pytest.approx(-0.6)
    assert page.heard_late(log[:2], 10.0, 7.5) == 0.0


def heard(start, end, text, response="r1"):
    return dict(start=start, end=end, text=text, response=response)


def record(
    person_=(), speech=(), calls=(), errors=(), ended=False, duration=40.0, change=None
):
    return dict(
        duration=duration,
        change=change,
        person=list(person_),
        speech=list(speech),
        calls=list(calls),
        errors=list(errors),
        ended=ended,
    )


def call(t, name, **arguments):
    return dict(t=t, name=name, arguments=arguments)


PAUSE = [
    ("silent", "first.start", "rest.end"),
    ("responds", "rest"),
    ("says", "rest", ["12", "十二"], 15),
]
SAID = [person("first", 2.0, 3.0), person("rest", 4.2, 5.2)]


def test_a_good_talk_passes():
    talk = record(SAID, [heard(3.4, 3.9, "嗯"), heard(6.4, 8.0, "答案是十二。")])
    out = live.judge(talk, PAUSE)
    assert out["verdict"] == "pass" and out["checks"][1]["latency_s"] == 1.2


@pytest.mark.parametrize(
    "speech, failing",
    [
        ([heard(3.3, 5.0, "你是想問什麼呢")], "silent"),  # answered into the pause
        ([heard(12.0, 13.0, "十二")], "responds"),  # too late
        ([heard(6.0, 7.5, "答案是十三。")], "says"),
    ],
)
def test_a_bad_talk_fails_at_the_check(speech, failing):
    out = live.judge(record(SAID, speech), PAUSE)
    assert out["verdict"] == "fail"
    assert failing in [c["check"][0] for c in out["checks"] if c["result"] == "fail"]


def test_a_talk_in_which_nothing_happens_never_passes():
    out = live.judge(record(SAID), PAUSE)
    assert out["verdict"] == "fail" and out["checks"][-1]["check"] == [
        "something_happens"
    ]
    with pytest.raises(ValueError, match="something happens"):
        live.judge(record(SAID), [("silent", "start", "end"), ("no_errors",)])


def test_continue_and_stop_need_it_to_be_speaking():
    said = [person("cut", 8.0, 9.0)]
    going = [heard(4.0, 14.0, "一二三四五六七八九十")]
    stopped = [heard(4.0, 8.8, "一二三"), heard(10.0, 11.0, "好的", "r2")]
    assert live.judge(record(said, going), [("continues", "cut")])["verdict"] == "pass"
    assert (
        live.judge(record(said, stopped), [("continues", "cut")])["verdict"] == "fail"
    )
    quick = live.judge(record(said, stopped), [("stops", "cut")])
    assert quick["verdict"] == "pass" and quick["checks"][0]["stop_s"] == 0.8
    slow = live.judge(record(said, going), [("stops", "cut")])
    assert slow["verdict"] == "fail" and slow["checks"][0]["stop_s"] == 6.0
    for check in ("continues", "stops"):
        out = live.judge(
            record(said, [heard(20.0, 22.0, "好的知道了")]), [(check, "cut")]
        )
        assert out["verdict"] == "untested"
    never = live.judge(record([], going), [("continues", "cut")])
    assert never["verdict"] == "untested"


def test_tool_calls_are_all_and_only_the_expected_ones():
    spec = [("calls", [("book", {"day": ["二"]}), ("book", {"day": ["四", "thu"]})])]
    good = [call(5.0, "book", day="星期二"), call(9.0, "book", day="Thursday")]
    assert live.judge(record(calls=good), spec)["verdict"] == "pass"
    for bad in (good[:1], good + [call(12.0, "book", day="星期四")], good[::-1]):
        assert live.judge(record(calls=bad), spec)["verdict"] == "fail"


def test_reminders_once_for_each_time():
    spec = [("reminds", [7.0, 22.0], ["紅", "红"])]
    good = [
        heard(8.0, 9.0, "出現紅色圓形了"),
        heard(23.5, 24.5, "紅色圓形又來了", "r2"),
    ]
    assert live.judge(record(speech=good), spec)["verdict"] == "pass"
    for bad in (
        good[:1],
        good + [heard(30.0, 31.0, "紅色圓形還在喔", "r3")],
        [heard(2.0, 3.0, "我看到紅色圓形"), good[1]],  # before the thing was shown
    ):
        assert live.judge(record(speech=bad), spec)["verdict"] == "fail"


def test_the_makers_case():
    spec = [
        (
            "case_actions",
            [
                (9.0, "count", {"target": "spectators"}),
                (21.0, "count", {"target": "spectators"}),
            ],
            7.0,
        ),
        ("handles", ["13", "thirteen"], 2),
    ]
    calls = [
        call(10.2, "count", target="spectator"),
        call(22.1, "count", target="the spectators in view"),
    ]
    speech = [
        heard(12.0, 14.0, "There are 13 spectators."),
        heard(24.0, 26.0, "Thirteen spectators again.", "r2"),
    ]
    assert live.judge(record(calls=calls, speech=speech), spec)["verdict"] == "pass"
    early = [call(5.0, "count", target="spectators"), *calls]
    other = [calls[0], call(22.0, "scan_code", target="spectators")]
    wrong = [
        calls[0],
        call(22.0, "count", target="audience"),
    ]  # the maker's matcher does not take it
    late = [calls[0], call(25.0, "count", target="spectators")]
    for bad in (early, other, wrong, late, calls[:1]):
        assert live.judge(record(calls=bad, speech=speech), spec)["verdict"] == "fail"
    assert (
        live.judge(record(calls=calls), spec)["verdict"] == "fail"
    )  # never said the number


def test_numbers_and_languages():
    assert live.holds("電話是零九一二，三四五，六七八。", ["0912345678"])
    assert live.holds("十二月三十一號", ["12月31"])
    assert not live.holds("零九一二三四五六七九", ["0912345678"])
    assert live.language_of("臺灣這個說法") == "zh-Hant"
    assert live.language_of("这个问题") == "zh-Hans"
    assert live.language_of("The capital is Tokyo") == "en"


def test_segments_part_at_silence_and_at_another_response():
    chunk = lambda a, b, text, spans, r="r1": dict(
        start=a, end=b, text=text, response=r, spans=spans
    )
    parts = live.segments(
        [
            chunk(1.0, 2.0, "你", [[1.0, 2.0]]),
            chunk(2.0, 3.0, "好", [[2.1, 2.4]]),
            chunk(3.0, 4.0, "啊", [[3.5, 4.0]]),
            chunk(4.0, 5.0, "嗨", [[4.0, 4.5]], "r2"),
        ]
    )
    assert [(p["start"], p["end"], p["text"]) for p in parts] == [
        (1.0, 2.4, "你好"),
        (3.5, 4.0, "啊"),
        (4.0, 4.5, "嗨"),
    ]


def test_every_talk_has_a_positive_check_and_known_moments():
    for stem, spec in live.chosen(",".join(live.data.SCENARIOS), None):
        assert live.POSITIVE & {c[0] for c in spec["checks"]}, stem
        labels = {p["label"] for p in spec["play"]} | {"start", "end", "change"}
        for check in spec["checks"]:
            named = {
                "silent": check[1:3],
                "responds": check[1:2],
                "says": check[1:2],
                "continues": check[1:2],
                "stops": check[1:2],
                "reads": check[1:2],
                "language": check[1:2],
                "then_quiet": check[1:2],
            }
            for name in named.get(check[0], ()):
                assert name.split(".")[0] in labels, (stem, check)
        live.judge(
            record(), spec["checks"]
        )  # every check runs on an empty talk, and none passes it
        assert live.judge(record(), spec["checks"])["verdict"] != "pass", stem
    assert (
        len(list(live.chosen("pause,backchannel,interrupt,room,correction", None)))
        == 25
    )


def test_what_the_client_stopped_was_never_heard():
    chunk = dict(start=1.0, end=2.0, text="a", response="r", spans=[[1.0, 2.0]])
    later = dict(chunk, start=2.0, end=3.0, text="b", spans=[[2.0, 3.0]])
    kept = live.cut_chunks([chunk, later], 1.5)
    assert kept == [dict(chunk, end=1.5, spans=[[1.0, 1.5]])]


def test_a_hand_over_must_carry_what_was_said():
    record = dict(
        calls=[dict(name="delegate_task", arguments={"request": "把照片按日期分类"})]
    )
    record.update(speech=[], person=[], errors=[], ended=False, duration=30)
    ok = live.check(record, ["handed", [["照片"], ["日期"]]])
    bad = live.check(record, ["handed", [["照片"], ["城市"]]])
    assert (ok["result"], bad["result"]) == ("pass", "fail")


def test_a_result_told_in_another_language_fails():
    record = dict(calls=[], person=[], errors=[], ended=False, duration=30, told=10.0)
    record["speech"] = [heard(11.0, 14.0, "Here are the five files.")]
    assert live.check(record, ["result_in", "zh"])["result"] == "fail"
    record["speech"] = [heard(11.0, 14.0, "資料夾裡有五個檔案。")]
    assert live.check(record, ["result_in", "zh"])["result"] == "pass"
    record["told"] = None
    assert live.check(record, ["result_in", "zh"])["result"] == "untested"


def test_every_page_talk_can_be_judged():
    from scripts.realmodel import check_live_page as page

    for name, spec in page.page_talks().items():
        said = [person("ask", 1.5, 3.0)]
        record = dict(calls=[], speech=[heard(4.0, 5.0, "紅")], person=said, errors=[])
        record.update(ended=False, duration=spec["seconds"], change=spec.get("change"))
        assert live.judge(record, spec["checks"])["verdict"], name


def test_a_remark_before_the_red_is_no_false_alarm():
    record = dict(calls=[], person=[], errors=[], ended=False, duration=30)
    spec = ["announces", 14.0, ["紅", "红", "red"]]
    before = heard(10.0, 12.0, "目前看到的是藍色圓圈，不是紅色的。")
    record["speech"] = [before, heard(17.0, 19.0, "現在出現了一個紅色圓圈。", "r2")]
    assert live.check(record, spec)["result"] == "pass"
    record["speech"] = [heard(9.0, 11.0, "紅色圓圈出現了。"), record["speech"][1]]
    assert live.check(record, spec)["result"] == "fail"
