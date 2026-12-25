"""``json_valid``: a tool call's arguments against its schema, as a value, a JSON text or the pieces a stream sends."""

from yunshu_verify.expect import check

SCHEMA = {
    "type": "object",
    "$defs": {
        "node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/node"}}}
    },
    "properties": {"root": {"$ref": "#/$defs/node"}},
}


def _check(body):
    return check({"json": "a", "json_valid": SCHEMA}, 200, {}, body, "")


def test_a_valid_value_text_or_stream_passes():
    assert _check({"a": {"root": {"next": {}}}}) is None
    assert _check({"a": '{"root": {}}'}) is None
    assert _check({"a": ['{"roo', 't": {}}']}) is None


def test_an_invalid_or_cut_value_fails():
    assert _check({"a": {"root": {"next": 1}}})
    assert _check({"a": '{"root": '})
    assert _check({})
