"""A setting sent to the speech stream reaches the Thinker, or the request is refused by the setting's name."""

import pytest
from pydantic import ValidationError

from yunshu_gateway.routers.omni import OmniSpeechRequest


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("repetition_penalty", 1.3),
        ("frequency_penalty", 0.5),
        ("presence_penalty", -0.5),
        ("logit_bias", {"42": -100}),
    ],
)
def test_a_penalty_or_bias_reaches_the_sampler(name, value):
    got = OmniSpeechRequest(text="hi", **{name: value}).sampling()
    assert got[name] == ({42: -100.0} if name == "logit_bias" else value)


@pytest.mark.parametrize("name", ["stop", "response_format", "logprobs", "tools"])
def test_a_setting_the_route_does_not_have_is_named(name):
    with pytest.raises(ValidationError, match=name):
        OmniSpeechRequest(text="hi", **{name: 1})


def test_a_bias_out_of_range_is_refused():
    with pytest.raises(ValidationError, match="between -100 and 100"):
        OmniSpeechRequest(text="hi", logit_bias={"42": 101})
