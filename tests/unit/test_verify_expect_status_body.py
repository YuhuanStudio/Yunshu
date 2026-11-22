from yunshu_verify.expect import check


def test_a_wrong_status_shows_the_start_of_the_body():
    msg = check({"status": 200}, 409, {}, None, '{"detail":"held by: stream abc 3.1s"}')
    assert msg.startswith("status 409, expected [200]") and "held by: stream abc" in msg
    assert check({"status": 200}, 409, {}, None, "") == "status 409, expected [200]"
