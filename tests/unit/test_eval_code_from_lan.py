"""``python_tests`` graders run code: refused to a network caller without a key, and this Mac's own evals are not
treated as one."""

import asyncio
from pathlib import Path

import pytest

from yunshu_gateway import evals_answer_match as am
from yunshu_gateway.conversations_store import ConversationError
from yunshu_gateway.security import outward

GRADER = {
    "name": "g",
    "type": "yunshu.answer_match",
    "extract": "python_tests",
    "input": "{{item.a}}",
    "tests": "def check(c): pass",
    "entry_point": "f",
}


def _invalid(message, param=None):
    raise AssertionError(message)


@pytest.fixture
def lan(monkeypatch):
    monkeypatch.delenv("YUNSHU_OPEN_LAN_TOOLS", raising=False)
    outward.mark(True)
    yield
    outward.mark(False)


def test_refused_when_created_and_when_graded(lan, monkeypatch):
    ran = []

    async def run_python(*a, **kw):
        ran.append(a)
        return True

    monkeypatch.setattr(am, "run_python", run_python)
    with pytest.raises(ConversationError) as err:
        am.validate(GRADER, _invalid)
    assert err.value.status == 403
    with pytest.raises(ConversationError):
        asyncio.run(am.answer_match(GRADER, {"item": {"a": "x"}, "sample": {}}, None))
    assert not ran
    monkeypatch.setenv("YUNSHU_OPEN_LAN_TOOLS", "1")
    am.validate(GRADER, _invalid)


def test_this_mac_may():
    outward.mark(False)
    am.validate(GRADER, _invalid)


def test_the_runner_calls_the_server_as_nobody_on_the_network():
    # source-scan: the in-process client of the runner must have no network address (it is built inside a task)
    source = (Path(am.__file__).with_name("evals_runner.py")).read_text()
    assert "client=outward.IN_PROCESS" in source
