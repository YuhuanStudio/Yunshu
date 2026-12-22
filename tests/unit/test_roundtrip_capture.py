from yunshu_engine.roundtrip_capture import RoundTripTracker


def test_whole_and_partial_and_unrelated():
    t = RoundTripTracker()
    assert t.observe_prompt([1, 2, 3]) is None
    t.add([1, 2, 3], [10, 11, 12, 13])
    # next turn re-renders the generation exactly, then continues
    r = t.observe_prompt([1, 2, 3, 10, 11, 12, 13, 99])
    assert (
        r["matched_gen"] == 4 and r["whole_gen_reproduced"] and r["prev_gen_len"] == 4
    )
    # template changes token 3 of the generation (e.g. stripped whitespace)
    r = t.observe_prompt([1, 2, 3, 10, 11, 77, 78, 99])
    assert r["matched_gen"] == 2 and not r["whole_gen_reproduced"]
    assert (
        r["diverge_at_gen"] == 2
        and r["prev_ids"][:1] == [12]
        and r["new_ids"][:1] == [77]
    )
    # a different conversation matches nothing
    assert t.observe_prompt([5, 6, 7, 8]) is None
    # a re-rendered prompt tail loses part of the earlier prompt: counted, nothing reusable
    r = t.observe_prompt([1, 2, 9, 10])
    assert r["prompt_tail_lost"] == 1 and r["matched_gen"] == 0
    # compaction (almost nothing of the earlier prompt kept) matches nothing
    assert t.observe_prompt([1, 8, 9, 10, 11, 12]) is None


def test_report_summarizes(tmp_path):
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "rtr",
        __import__("pathlib").Path(__file__).resolve().parents[2]
        / "scripts/research/agentic/roundtrip_report.py",
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    f = tmp_path / "c.jsonl"
    f.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"round_trip": None},
                {
                    "round_trip": {
                        "matched_gen": 3,
                        "prev_gen_len": 4,
                        "whole_gen_reproduced": False,
                    }
                },
                {
                    "round_trip": {
                        "matched_gen": 4,
                        "prev_gen_len": 4,
                        "whole_gen_reproduced": True,
                    }
                },
            ]
        )
    )
    s = m.summarize([str(f)])
    assert (s["pairs"], s["whole"], s["matched_gen"], s["prev_gen"]) == (2, 1, 7, 8)


def test_flatten_ids_accepts_list_nested_and_array():
    import numpy as np

    from yunshu_engine.roundtrip_capture import flatten_ids

    assert flatten_ids([1, 2, 3]) == [1, 2, 3]
    assert flatten_ids([[1, 2, 3]]) == [1, 2, 3]
    assert flatten_ids(np.array([[1, 2], [3, 4]])) == [1, 2, 3, 4]


def test_capture_file_is_bounded(tmp_path):
    # source-scan: none; the text read here is the capture file the code just wrote
    from yunshu_engine.roundtrip_capture import append_capture

    path = tmp_path / "logs" / "c.jsonl"
    for i in range(40):
        append_capture(str(path), {"i": i, "text": "x" * 100}, max_bytes=1000)
    files = sorted(path.parent.iterdir())
    assert [f.name for f in files] == ["c.jsonl", "c.jsonl.1"]
    assert all(f.stat().st_size <= 1000 for f in files)
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in files)
    assert '"i": 39' in path.read_text()
    # a reply larger than the cap leaves its counts, not its text
    append_capture(
        str(path),
        {"i": 40, "text": "y" * 5000, "token_ids": [1] * 5000},
        max_bytes=1000,
    )
    assert path.stat().st_size <= 1000 and "yyyy" not in path.read_text()


def test_tracker_holds_token_ids_compactly():
    t = RoundTripTracker()
    t.add(list(range(100_000)), [1, 2])
    assert sum(seq.nbytes for _, seq, _ in t._seqs) <= 4 * 100_002
