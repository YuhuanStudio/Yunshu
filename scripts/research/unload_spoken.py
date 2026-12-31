"""What stays after the server unloads a model that speaks: the real app on a port of our own, asked over HTTP.

``unload_spoken.py MODEL_DIR OUT.json [--loads 3]``: each load answers a text question, a spoken one and a spoken one
whose client leaves after the first sound, then is unloaded through the API. Needs the GPU (run under gpuq).
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)
if __name__ == "__main__":
    _hermetic.scrub(in_place=True)

import argparse
import gc
import json
import logging
import os
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path

LEAK_BYTES = 1 << 29
SPOKEN = {"modalities": ["text", "audio"], "audio": {"voice": "en", "format": "pcm16"}}


def requests(model: str) -> list[tuple[str, dict]]:
    """``(name, body)`` of the three requests of one load, in order."""

    def body(text: str, **more) -> dict:
        return {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "temperature": 0,
            **more,
        }

    return [
        ("text", body("Explain how rain forms.", max_tokens=100)),
        ("spoken", body("Say hello and count to five.", max_tokens=64, **SPOKEN)),
        (
            "cancelled",
            body("Tell me a long story.", max_tokens=300, stream=True, **SPOKEN),
        ),
    ]


def refused(response) -> None:
    if response.status_code != 200:
        response.read()
        raise SystemExit(f"{response.status_code}: {response.text[:600]}")


def ask(client, name: str, body: dict) -> None:
    if not body.get("stream"):
        response = client.post("/v1/chat/completions", json=body)
        refused(response)
        return
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        refused(response)
        for line in response.iter_lines():
            if '"audio"' in line and '"data"' in line:
                return  # the client leaves at the first sound
    raise SystemExit(f"{name}: no sound came")


def voice_parts() -> list:
    """Weak references to what the voice path and the model manager hold while the model is loaded."""
    from yunshu_gateway.main import app
    from yunshu_gateway.routers import omni

    held = []
    for entry in app.state.registry.model_manager._entries.values():
        if entry.engine is not None:
            held += [entry.engine, entry.engine._model]
            held += [m for _, m in entry.engine._model.named_modules()]
    voice = omni._omni_engine
    if voice is not None:
        speaker = voice._native_speaker
        held.append(voice)
        if speaker is not None:
            held += [speaker, speaker._head, speaker._flow, speaker._vocoder]
    return [weakref.ref(x) for x in held if x is not None]


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--loads", type=int, default=3)
    args = p.parse_args(argv)
    home = Path(tempfile.mkdtemp(prefix="unload-spoken-", dir=args.out.parent))
    (home / "models").mkdir()
    (home / "models" / args.model.name).symlink_to(args.model.resolve())
    os.environ.update(
        HOME=str(home),
        YUNSHU_MULTI_MODEL="1",
        YUNSHU_MODELS_DIR=str(home / "models"),
        YUNSHU_AUTH_DISABLED="1",
        HF_HUB_OFFLINE="1",
    )
    import httpx
    import mlx.core as mx
    import uvicorn
    from reload_census import chain_to_root, footprint_bytes, holders

    from yunshu_gateway.main import app
    from yunshu_verify.serverlaunch import free_port

    logging.basicConfig(level=logging.WARNING)
    said: list[str] = []

    class Keep(logging.Handler):
        def emit(self, record):
            if "Unloaded model" in record.getMessage():
                said.append(record.getMessage())

    log = logging.getLogger("yunshu_engine.model_manager")
    log.setLevel(logging.INFO)
    log.addHandler(Keep())
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    threading.Thread(target=server.run, daemon=True).start()
    rows: list[dict] = []
    with httpx.Client(
        base_url=f"http://127.0.0.1:{port}", timeout=600, trust_env=False
    ) as client:
        while not server.started:
            time.sleep(0.2)
        name = args.model.name  # a request loads the model it names
        for load in range(1, args.loads + 1):
            said.clear()
            refused(client.post("/v1/models/load", json={"model": name}))
            steps = {}
            for kind, body in requests(name):
                ask(client, kind, body)
                time.sleep(1)
                steps[kind] = round(mx.get_active_memory() / 2**30, 2)
            refs = voice_parts()
            time.sleep(2)  # the cancelled turn ends
            response = client.post(f"/v1/models/unload/{name}")
            refused(response)
            row = {"load": load, "loaded_gb": steps, "said": said[-1] if said else None}
            row["active_gb"] = round(mx.get_active_memory() / 2**30, 2)
            row["footprint_gb"] = round(footprint_bytes() / 2**30, 2)
            gc.collect()
            mx.clear_cache()
            alive = [r() for r in refs if r() is not None]
            row["active_after_gc_gb"] = round(mx.get_active_memory() / 2**30, 2)
            row["alive_n"] = len(alive)
            row["alive"] = sorted({type(o).__name__ for o in alive})[:16]
            if alive:
                kinds: dict[str, object] = {}
                for o in alive:
                    kinds.setdefault(type(o).__name__, o)
                row["chains"] = [chain_to_root(o) for o in list(kinds.values())[:4]]
                del kinds
            if mx.get_active_memory() > LEAK_BYTES:
                row["globals"] = [[root, round(n / 2**30, 2)] for n, root in holders(8)]
            del alive
            rows.append(row)
            args.out.write_text(json.dumps(rows, indent=1))
            print(json.dumps(row), flush=True)
    server.should_exit = True
    print("complete", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
