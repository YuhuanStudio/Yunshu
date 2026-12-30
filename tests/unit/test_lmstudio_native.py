"""LM Studio's native paths, through the real app and a scripted engine (B-291)."""

from __future__ import annotations

from tests.support.wire_harness import Script, install
from yunshu_engine.model_manager import ModelType

THINK = [("plan", "reasoning")]


def _events(raw: str) -> list[str]:
    return [line[7:] for line in raw.splitlines() if line.startswith("event: ")]


def test_v0_models_and_chat(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["Hel", "lo"]))
    listed = client.get("/api/v0/models").json()
    assert listed["object"] == "list" and listed["data"]
    one = listed["data"][0]
    assert {"id", "type", "state", "max_context_length"} <= set(one)
    assert client.get(f"/api/v0/models/{one['id']}").json()["id"] == one["id"]
    reply = client.post(
        "/api/v0/chat/completions",
        json={"model": "scripted", "messages": [{"role": "user", "content": "hi"}]},
    ).json()
    assert reply["choices"][0]["message"]["content"] == "Hello"


def test_v1_chat_and_models(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=[*THINK, "Hel", "lo"]))
    assert client.get("/api/v1/models").json()["models"][0]["key"]
    reply = client.post(
        "/api/v1/chat", json={"model": "scripted", "input": "hi", "store": False}
    )
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert [i["type"] for i in body["output"]] == ["reasoning", "message"], body
    assert body["output"][1]["content"] == "Hello" and "response_id" not in body
    assert body["stats"]["total_output_tokens"] > 0


def test_v1_chat_stream(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=[*THINK, "Hel", "lo"]))
    raw = client.post(
        "/api/v1/chat", json={"model": "scripted", "input": "hi", "stream": True}
    ).text
    seen = _events(raw)
    assert seen[0] == "chat.start" and seen[-1] == "chat.end", raw
    order = [e for e in seen if not e.endswith(".delta")]
    assert order == [
        "chat.start",
        "reasoning.start",
        "reasoning.end",
        "message.start",
        "message.end",
        "chat.end",
    ]


def test_a_plugin_integration_is_refused(monkeypatch):
    client, _ = install(monkeypatch)
    r = client.post(
        "/api/v1/chat",
        json={"model": "scripted", "input": "x", "integrations": ["mcp/playwright"]},
    )
    assert r.status_code == 400


class _Entry:
    """One loaded entry, in the fields a listing reads."""

    model_id = "scripted"
    model_path = "/nonexistent/scripted"
    # every real entry carries a detected type (ModelEntry defaults to LLM); None here would be
    # a shape the manager never builds
    model_type = ModelType.LLM
    is_loaded = True
    is_loading = False
    is_pinned = False
    load_error = None
    load_time = 0
    estimated_bytes = 1 << 30

    def __init__(self, engine):
        self.engine = engine


class _Manager:
    """The model manager the load and unload paths need: one known model, unloads kept."""

    def __init__(self, engine):
        self._engine = engine
        self.unloaded: list[str] = []

    def resolve_model_id(self, model_id):
        return model_id if model_id == "scripted" else None

    async def get_engine(self, model_id, engine_config=None):
        if model_id != "scripted":
            raise KeyError(model_id)
        return self._engine

    def get_entry(self, model_id):
        return _Entry(self._engine) if model_id == "scripted" else None

    def list_entries(self):
        return [_Entry(self._engine)]

    async def unload_model(self, model_id, force=False):
        self.unloaded.append(model_id)
        return True


def test_v1_load_and_unload(monkeypatch, tmp_path):
    """LM Studio's load and unload paths, onto the model manager the console uses."""
    from tests.support.gateway_registry import registry

    # a checkpoint with the two facts a card is read for, so the echo is a number, not a null
    (tmp_path / "config.json").write_text(
        '{"model_type":"qwen3","max_position_embeddings":40960,'
        '"quantization":{"bits":4,"group_size":64}}'
    )
    monkeypatch.setattr(_Entry, "model_path", str(tmp_path))

    client, engine = install(monkeypatch)
    manager = _Manager(engine)
    monkeypatch.setattr(registry(), "model_manager", manager)

    loaded = client.post("/api/v1/models/load", json={"model": "scripted"})
    assert loaded.status_code == 200, loaded.text
    body = loaded.json()
    assert body["instance_id"] == "scripted" and body["status"] == "loaded"
    assert body["type"] in ("llm", "embedding", "decision")
    assert body["load_time_seconds"] >= 0
    assert "load_config" not in body

    echoed = client.post(
        "/api/v1/models/load", json={"model": "scripted", "echo_load_config": True}
    )
    assert echoed.status_code == 200, echoed.text
    config = echoed.json()["load_config"]
    # what the instance runs at, the same figures /api/v1/models lists for it
    listed = client.get("/api/v1/models").json()["models"][0]
    assert config["context_length"] == 40960 == listed["max_context_length"]
    assert config["quantization"] == listed["quantization"]["name"]

    # the instance serves while it is loaded
    served = client.post(
        "/v1/chat/completions",
        json={"model": "scripted", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert served.status_code == 200, served.text
    assert served.json()["choices"][0]["message"]["content"]

    # a config this server does not have per instance is named, not silently dropped
    for knob in (
        "context_length",
        "eval_batch_size",
        "flash_attention",
        "num_experts",
        "offload_kv_cache_to_gpu",
    ):
        refused = client.post(
            "/api/v1/models/load", json={"model": "scripted", knob: 1}
        )
        assert refused.status_code == 400, (knob, refused.text)
        assert knob in refused.text

    assert client.post("/api/v1/models/load", json={"model": "nope"}).status_code == 404
    assert client.post("/api/v1/models/load", json={}).status_code == 400

    unloaded = client.post("/api/v1/models/unload", json={"instance_id": "scripted"})
    assert unloaded.status_code == 200, unloaded.text
    assert unloaded.json() == {"instance_id": "scripted"}
    assert manager.unloaded == ["scripted"]
    assert client.post("/api/v1/models/unload", json={}).status_code == 400


class _Job:
    """A download job, in the fields `to_dict` gives: the registry's own vocabulary."""

    def __init__(self, id: str = "job_1", **fields):
        self.id = id
        self.state = fields.pop("state", "running")
        self.bytes_total = fields.pop("bytes_total", 1000)
        self.bytes_done = fields.pop("bytes_done", 400)
        self.rate_bps = fields.pop("rate_bps", 200.0)
        self.eta_s = fields.pop("eta_s", 3.0)
        self.started = fields.pop("started", 1_770_000_000.0)
        self.finished = fields.pop("finished", None)
        self.error = fields.pop("error", None)
        assert not fields, fields

    def to_dict(self, detail=False):
        return {
            "id": self.id,
            "state": self.state,
            "bytes_total": self.bytes_total,
            "bytes_done": self.bytes_done,
            "rate_bps": self.rate_bps,
            "eta_s": self.eta_s,
            "started": self.started,
            "finished": self.finished,
            "error": self.error,
        }


class _Registry:
    def __init__(self, *jobs: _Job):
        self.submitted: list[tuple] = []
        self.jobs = {job.id: job for job in jobs}

    def preflight(self, *args, **kwargs):
        pass

    def get(self, job_id):
        return self.jobs.get(job_id)

    def position(self, job_id):
        return 0

    def submit(self, repo, **kwargs):
        self.submitted.append((repo, kwargs))
        job = _Job()
        self.jobs[job.id] = job
        return job


def test_v1_download_names_what_it_cannot_take(monkeypatch):
    """A download here is a hub repo; the job comes back in LM Studio's fields."""
    from yunshu_gateway import downloads as dl

    client, _ = install(monkeypatch)
    reg = _Registry()
    monkeypatch.setattr(dl, "get_registry", lambda: reg)

    refused = client.post(
        "/api/v1/models/download",
        json={"model": "org/model", "quantization": "4bit"},
    )
    assert refused.status_code == 400, refused.text
    assert "quantization" in refused.text
    assert reg.submitted == []

    started = client.post("/api/v1/models/download", json={"model": "org/model"})
    assert started.status_code == 202, started.text
    body = started.json()
    assert reg.submitted and reg.submitted[0][0] == "org/model"
    assert body["job_id"] == "job_1" and body["status"] == "downloading"
    assert body["downloaded_bytes"] == 400 and body["total_size_bytes"] == 1000
    assert body["bytes_per_second"] == 200.0
    assert body["started_at"].endswith("Z") and "estimated_completion" in body

    # what was just started can be polled again
    polled = client.get("/api/v1/models/download/status/job_1")
    assert polled.status_code == 200, polled.text
    assert polled.json()["status"] == "downloading"


def test_v1_download_status_reports_the_job(monkeypatch):
    """A started job is polled through LM Studio's own fields, not ours: `done` is
    `completed` there, and an id this server does not know is a 404."""
    from yunshu_gateway import downloads as dl

    client, _ = install(monkeypatch)
    done = _Job(
        id="job_9",
        state="done",
        bytes_done=1000,
        eta_s=None,
        rate_bps=None,
        finished=1_770_000_100.0,
    )
    monkeypatch.setattr(dl, "get_registry", lambda: _Registry(done))

    asked = client.get("/api/v1/models/download/status/job_9")
    assert asked.status_code == 200, asked.text
    body = asked.json()
    assert body["job_id"] == "job_9" and body["status"] == "completed"
    assert body["downloaded_bytes"] == 1000 == body["total_size_bytes"]
    assert body["completed_at"].endswith("Z") and "estimated_completion" not in body
    assert body["started_at"].endswith("Z") and "bytes_per_second" not in body

    unknown = client.get("/api/v1/models/download/status/job_nope")
    assert unknown.status_code == 404, unknown.text


def test_the_download_status_of_this_server_is_not_an_open_route(monkeypatch):
    """Reading a job's status names the checkpoint this machine is pulling, so the route carries
    the gate ``GET /v1/yunshu/downloads/{job_id}`` carries: with no auth configured, a caller that
    is not this machine is refused instead of answered (deny by default)."""
    from yunshu_gateway import downloads as dl

    client, _ = install(monkeypatch)
    monkeypatch.setattr(
        dl, "get_registry", lambda: _Registry(_Job(id="job_9", state="downloading"))
    )
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)

    asked = client.get("/api/v1/models/download/status/job_9")
    assert asked.status_code == 401, asked.text
