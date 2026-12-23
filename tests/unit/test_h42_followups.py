"""Small cases the H42 review found."""

from __future__ import annotations

import asyncio
import time

import pytest

from yunshu_gateway import responses_context as ctx
from yunshu_gateway.files_store import FileStore
from yunshu_gateway.server_tools.chat_bridge import _ChunkWriter


def test_an_answered_local_shell_call_is_not_kept():
    call = {"type": "local_shell_call", "id": "lsh_1", "action": {}}
    output = {"type": "local_shell_call_output", "id": "lsh_1", "output": "ok"}
    assert ctx._items_to_keep([call, output]) == []
    assert ctx._items_to_keep([call]) == [call]


def test_an_input_file_without_a_batch_is_removed(tmp_path, monkeypatch):
    store = FileStore(tmp_path, 1 << 20, None)
    bid = "batch_" + "a" * 24
    store.write_batch_input(bid, b"{}\n")
    store.gc()
    assert store.batch_file(bid, "in").exists()  # it may still be being created
    later = time.time() + 30 * 86400
    monkeypatch.setattr("yunshu_gateway.files_store.time.time", lambda: later)
    store.gc()
    assert not store.batch_file(bid, "in").exists()


def test_logprobs_of_an_empty_text_delta_are_sent():
    entry = {"token": "", "logprob": -1.0}
    [frame] = _ChunkWriter("m", False).feed(
        {"type": "response.output_text.delta", "delta": "", "logprobs": [entry]}
    )
    assert b'"logprobs"' in frame


@pytest.mark.asyncio
async def test_a_new_reply_stops_the_draining_one_first():
    from tests.unit.test_webrtc_playback_tail import _session, _speak

    s, track, types = _session()
    await _speak(s)
    await s.send_event(
        {"type": "response.created", "response": {"id": "r2", "modalities": ["audio"]}}
    )
    await s.send_event(
        {"type": "response.audio.delta", "response_id": "r2", "delta": "AAAA"}
    )
    got = types()
    assert got.index("output_audio_buffer.stopped") < len(got) - 1 - got[::-1].index(
        "output_audio_buffer.started"
    )
    assert s._draining is None
    track.clear()
    await asyncio.sleep(0.02)
    assert types().count("output_audio_buffer.stopped") == 1
