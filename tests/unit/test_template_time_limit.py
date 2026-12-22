"""A chat template that loops for ever is stopped; ordinary rendering is unchanged."""

import contextlib
import time

import pytest

pytest.importorskip("transformers")

from transformers.utils.chat_template_utils import render_jinja_template  # noqa: E402

from yunshu_engine import template_limit  # noqa: E402

CHAT = [[{"role": "user", "content": "hi"}]]
FOREVER = (
    "{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}"
)


def _render(template):
    return render_jinja_template(conversations=CHAT, chat_template=template)[0]


@pytest.fixture(autouse=True)
def _installed():
    template_limit.install()
    template_limit.install()  # once


def test_an_ordinary_template_renders():
    assert _render("{% for m in messages %}<{{ m.content }}>{% endfor %}") == ["<hi>"]


def test_an_endless_template_is_stopped_and_the_thread_is_usable(monkeypatch):
    monkeypatch.setattr(template_limit, "_LIMIT_S", 0.3)
    monkeypatch.setattr(template_limit, "_CHECK_S", 0.05)
    start = time.monotonic()
    with pytest.raises(template_limit.TemplateTimeoutError):
        _render(FOREVER)
    assert time.monotonic() - start < 10
    assert not template_limit._deadlines and not template_limit._fired
    assert _render("ok") == ["ok"]
    time.sleep(0.2)  # nothing is raised late


def test_a_render_that_ends_on_time_is_never_interrupted(monkeypatch):
    monkeypatch.setattr(template_limit, "_CHECK_S", 0.001)
    monkeypatch.setattr(template_limit, "_LIMIT_S", 0.0005)
    for _ in range(300):
        with contextlib.suppress(template_limit.TemplateTimeoutError):
            _render("x")
    for _ in range(100000):  # a stray exception would surface here
        pass


def test_the_message_names_the_long_conversation_too():
    text = str(template_limit.TemplateTimeoutError())
    assert "too many messages" in text and "broken" not in text


def test_an_exception_landing_after_the_render_still_unregisters(monkeypatch):
    thread_id = template_limit.threading.get_ident()
    real = template_limit._lock

    class Interrupted:
        hits = 0

        def __enter__(self):
            Interrupted.hits += 1
            if Interrupted.hits == 1:
                raise template_limit.TemplateTimeoutError
            return real.__enter__()

        def __exit__(self, *exc):
            return real.__exit__(*exc)

    template_limit._deadlines[thread_id] = 0.0
    monkeypatch.setattr(template_limit, "_lock", Interrupted())
    template_limit._finish(thread_id)
    assert thread_id not in template_limit._deadlines
