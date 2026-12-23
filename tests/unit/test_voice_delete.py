"""A saved voice and its consent can be deleted, with their recordings (B-309)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from yunshu_gateway.files_store import get_store
from yunshu_gateway.main import create_app
from yunshu_gateway.routers import voices


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path))
    return TestClient(create_app())


def test_a_deleted_voice_is_gone_with_its_recording(client):
    record = voices.put_record(b"RIFF", {"object": "audio.voice", "name": "me"})
    consent = voices.put_record(
        b"RIFF", {"object": "audio.voice_consent", "name": "me"}
    )
    blob = voices.get_record(record["id"], "voice_")["_recording"]
    r = client.delete(f"/v1/audio/voices/{record['id']}")
    assert r.json() == {"id": record["id"], "object": "audio.voice", "deleted": True}
    assert client.delete(f"/v1/audio/voices/{record['id']}").status_code == 404
    with pytest.raises(Exception, match="not found|No such"):
        get_store().read(blob)
    r = client.delete(f"/v1/audio/voice_consents/{consent['id']}")
    assert r.status_code == 200 and r.json()["deleted"] is True
