from yunshu_verify.expect import check


def test_a_wrong_status_shows_the_start_of_the_body():
    msg = check({"status": 200}, 409, {}, None, '{"detail":"held by: stream abc 3.1s"}')
    assert msg.startswith("status 409, expected [200]") and "held by: stream abc" in msg
    assert check({"status": 200}, 409, {}, None, "") == "status 409, expected [200]"


def test_a_streamed_expectation_failing_on_no_events_shows_what_the_model_said():
    events = [
        {
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "The "},
        },
        {
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "word."},
        },
    ]
    body = {"events": events, "done": True}
    msg = check(
        {"json": "events.*.delta.citation.type", "joined_matches": "^char"},
        200,
        {},
        body,
        "",
    )
    assert msg and "streamed text: 'The word.'" in msg
