"""Model-surface snapshot for a before / after comparison (GB5): /v1/models, Ollama /api/tags + /api/show, Anthropic /v1/models.

    scripts/realmodel/serve_and_run.sh MODEL PORT scripts/verify/svc_models_surface.py PORT OUT.json

Writes the normalized JSON bodies (volatile fields dropped); compare two runs with `diff`.
"""

from __future__ import annotations

import json
import sys
import urllib.request

PORT, OUT = sys.argv[1], sys.argv[2]
BASE = f"http://localhost:{PORT}"
VOLATILE = {
    "created",
    "created_at",
    "modified_at",
    "expires_at",
    "uptime",
    "load_duration",
    "total_duration",
}


def call(path: str, body: dict | None = None, headers: dict | None = None):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"content-type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in sorted(x.items()) if k not in VOLATILE}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


models = call("/v1/models")
mid = models["data"][0]["id"]
out = {
    "/v1/models": clean(models),
    "/v1/models/{id}": clean(call(f"/v1/models/{mid}")),
    "/api/tags": clean(call("/api/tags")),
    "/api/show": clean(call("/api/show", {"model": mid})),
    "anthropic /v1/models": clean(
        call(
            "/v1/models", headers={"anthropic-version": "2023-06-01", "x-api-key": "x"}
        )
    ),
}
json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
print("JSON", json.dumps(out, sort_keys=True))
print("wrote", OUT, {k: len(json.dumps(v)) for k, v in out.items()})
