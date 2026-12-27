from yunshu_verify.copied import copied_share


def test_copied_share_counts_windows_and_overlap():
    assert copied_share(list(range(10)), list(range(10)) + [99]) == 10 / 11
    assert copied_share([], list(range(8)) * 2) == 0.5
    assert copied_share([], list(range(7))) == 0
    assert copied_share(None, [1] * 10) is None
    assert copied_share([], []) is None


def test_copy_coverage_matches_independent_run_scan():
    import random

    rng = random.Random(124)
    for _ in range(100):
        prompt = [rng.randrange(3) for _ in range(30)]
        reply = [rng.randrange(3) for _ in range(40)]
        reply[10:25] = prompt[:15]
        covered = set()
        for i in range(len(reply)):
            for source in (prompt, reply[:i]):
                for j in range(len(source)):
                    n = 0
                    while (
                        i + n < len(reply)
                        and j + n < len(source)
                        and reply[i + n] == source[j + n]
                    ):
                        n += 1
                    if n >= 8:
                        covered.update(range(i, i + n))
        assert copied_share(prompt, reply) == len(covered) / len(reply)


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [int(x) for x in text.split()]


def test_retokenization_is_labelled_and_captured_ids_take_precedence():
    from yunshu_verify.copied import approximate, measure

    text = " ".join(map(str, range(10)))
    assert measure(text, text, tokenizer=Tokenizer()) == dict(
        copied=1.0, copied_source=approximate
    )
    assert measure(
        text, text, tokenizer=Tokenizer(), prompt_ids=[], reply_ids=list(range(10))
    ) == dict(copied=0.0, copied_source="exact IDs")
    assert (
        measure(text, None, tokenizer=Tokenizer(), reply_ids=list(range(10)))["copied"]
        == 1.0
    )
    assert measure(None, text, tokenizer=Tokenizer())["copied"] == "not known"
    assert measure(text, text)["copied"] == "not known"
    assert measure(text, "", tokenizer=Tokenizer())["copied"] == "not known"


def test_aggregate_propagates_unknowns_and_formats_percentages():
    from yunshu_verify.copied import aggregate, display

    rows = [
        dict(copied=0.2, copied_source="exact IDs"),
        dict(copied=0.4, copied_source="exact IDs"),
    ]
    assert aggregate(rows)["copied"] == 0.30000000000000004
    assert display(aggregate(rows)) == "30.0% (exact IDs)"
    rows.append(dict(copied="not known"))
    assert display(aggregate(rows)) == "not known"
    assert display({}) == "not known"


def test_speed_comparison_keeps_copy_evidence_without_changing_verdicts():
    from yunshu_verify.ab import series_of, speed_compare

    metrics = [
        dict(
            kind="timing",
            arm=arm,
            round=rnd,
            name="decode_tps",
            value=100,
            unit="tok/s",
            copied=0.25,
            copied_source="exact IDs",
        )
        for rnd in range(3)
        for arm in ("base", "cand")
    ]
    row = speed_compare(series_of(metrics))["cells"][0]
    assert row["copied"] == 0.25
    assert row["verdict"] == "neutral"


def test_census_refuses_previews_and_unretained_reasoning():
    from scripts.research.copied_census import census_row

    text = " ".join(map(str, range(10)))
    row = census_row(dict(prompt_text=text, text=text), Tokenizer(), None)
    assert row["copied"] == 1
    assert (
        census_row(dict(prompt_text=text, head=text), Tokenizer(), None)["copied"]
        == "not known"
    )
    assert (
        census_row(
            dict(prompt_text=text, text=text, reasoning_chars=10), Tokenizer(), None
        )["copied"]
        == "not known"
    )


def test_fullcmp_report_keeps_copy_percentage_and_marks_legacy_unknown(tmp_path):
    import json

    from scripts.dev import fullcmp_report as report

    raw = tmp_path / "fixture"
    raw.mkdir()
    path = raw / "B1.core.fixture.1K.c1.code.o512.single.th-off.none.greedy-r0.jsonl"
    record = dict(
        part="decode", phase="cold", dec_tps=100, copied=0.25, copied_source="exact IDs"
    )
    path.write_text(json.dumps(record) + "\n")
    rows, _ = report.collect(str(tmp_path))
    assert rows[0]["copied"] == 0.25
    del record["copied"]
    path.write_text(json.dumps(record) + "\n")
    rows, _ = report.collect(str(tmp_path))
    assert rows[0]["copied"] == "not known"


def test_census_checks_stored_prompt_hash_and_restores_followup_context(tmp_path):
    from scripts.research.copied_census import census_row

    prompt = tmp_path / "code-1024.txt"
    prompt.write_text(" ".join(map(str, range(10))))
    record = dict(
        prompt_file=str(prompt), prompt_file_sha256="wrong", text=prompt.read_text()
    )
    assert census_row(record, Tokenizer(), None)["copied"] == "not known"
    del record["prompt_file_sha256"]
    record["phase"] = "turn2"
    assert census_row(record, Tokenizer(), None)["copied"] == "not known"


def test_timed_wire_preserves_exact_reply_ids(monkeypatch):
    import json

    import httpx

    from yunshu_verify.executors._wire import timed_stream

    frames = [
        dict(
            choices=[
                dict(
                    delta=dict(content="x"),
                    logprobs=dict(content=[dict(token="x", token_id=23)]),
                )
            ]
        ),
        dict(choices=[], usage=dict(completion_tokens=1)),
    ]
    body = (
        "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
        + "data: [DONE]\n\n"
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=body)),
        base_url="http://local",
    ) as client:
        result = timed_stream(client, "fixture", "original prompt")
    assert result["reply_ids"] == [23]
    assert result["prompt"] == "original prompt"


def test_a_checkpoint_without_a_usable_tokenizer_json_is_unknown_not_a_crash(
    tmp_path, monkeypatch
):
    """Qwen4 brings tiktoken.model only: its first paired speed run ended on the label (12-27)."""
    from yunshu_verify import copied, session
    from yunshu_verify.sources import models

    ck = tmp_path / "tiktoken-only"
    ck.mkdir()
    (ck / "tiktoken.model").write_bytes(b"x")
    monkeypatch.setattr(session, "catalog_entry", lambda m: {"dir": str(ck)})
    monkeypatch.setattr(session, "model_dirs", lambda: [])
    monkeypatch.setattr(session, "resolve_model_dir", lambda e, d: ck)
    monkeypatch.setattr(models, "load_catalog", lambda: [])
    copied.local_tokenizer.cache_clear()
    assert copied.local_tokenizer(str(ck)) is None
    (ck / "tokenizer.json").write_text("not a tokenizer")
    copied.local_tokenizer.cache_clear()
    assert copied.local_tokenizer(str(ck)) is None
    assert copied.measure("a b", "a b", model=str(ck))["copied"] == copied.unknown
    copied.local_tokenizer.cache_clear()
