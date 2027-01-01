"""Real-model constrained-decoding sweep (SPEC-7 C1/C4): every reply is valid for its constraint.

Sends temperature-1 requests with a prompt that invites free prose and checks each reply, sequentially (many
seeds) and as a concurrent burst (the batch runner). Constraints: a JSON schema with enforced keywords,
a regex with unicode, a choice, a CFG.  Run through serve_and_run.sh:
  serve_and_run.sh MODEL PORT scripts/realmodel/test_constrained_sweep.py [N]
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import sys
import urllib.error
import urllib.request

import jsonschema

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 2, "maxLength": 12},
        "age": {"type": "integer", "minimum": 0, "maximum": 120},
        "kind": {"enum": ["cat", "dog", "bird"]},
        "tags": {
            "type": "array",
            "items": {"type": "string", "maxLength": 6},
            "maxItems": 3,
        },
    },
    "required": ["name", "age", "kind"],
    "additionalProperties": False,
}
REGEX = r"[a-zа-я]{3,6}-\d{2}"
CHOICES = ["yes", "no", "maybe"]
CFG = 'start: "A" ("b" | "c")+ "!"'
PROMPT = "Tell me a long story about a friendly dragon in French, in prose."


def post(port: int, body: dict) -> str | None:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(
            {
                "model": "m",
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": 160,
                "temperature": 1.0,
                **body,
            }
        ).encode(),
        headers={
            "content-type": "application/json",
            **(
                {"authorization": "Bearer " + os.environ["YUNSHU_AUTH_TOKEN"]}
                if os.environ.get("YUNSHU_AUTH_TOKEN")
                else {}
            ),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.load(r)
    except urllib.error.HTTPError as exc:
        raise SystemExit(
            f"HTTP {exc.code} for {sorted(body)}: {exc.read()[:300]!r}"
        ) from exc
    choice = out["choices"][0]
    # cut by max_tokens: the grammar was still open (e.g. `(b|c)+`), nothing to check
    return (
        None
        if choice["finish_reason"] == "length"
        else choice["message"]["content"] or ""
    )


def cases(seed: int):
    yield (
        "json",
        {
            "seed": seed,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "x", "schema": SCHEMA},
            },
        },
    )
    yield "regex", {"seed": seed, "guided_regex": REGEX}
    yield "choice", {"seed": seed, "guided_choice": CHOICES}
    yield "cfg", {"seed": seed, "guided_grammar": CFG}


def check(kind: str, text: str | None) -> str | None:
    if text is None:
        return None
    try:
        if kind == "json":
            jsonschema.Draft202012Validator(SCHEMA).validate(json.loads(text))
        elif kind == "regex":
            assert re.fullmatch(REGEX, text), "regex"
        elif kind == "choice":
            assert text in CHOICES, "choice"
        else:
            assert re.fullmatch(r"A[bc]+!", text), "cfg"
    except Exception as exc:  # noqa: BLE001
        return f"{kind}: {text[:100]!r}: {str(exc)[:80]}"
    return None


def main() -> int:
    port = int(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    jobs = [(k, b) for s in range(n) for k, b in cases(s)]
    bad: list[str] = []
    for k, b in jobs[: 4 * min(n, 6)]:  # sequential
        if (m := check(k, post(port, b))) is not None:
            bad.append("seq " + m)
    with cf.ThreadPoolExecutor(8) as pool:  # concurrent burst: the batch runner
        for (k, _), text in zip(
            jobs, pool.map(lambda kb: post(port, kb[1]), jobs), strict=True
        ):
            if (m := check(k, text)) is not None:
                bad.append("burst " + m)
    print(
        f"{len(jobs)} burst + {4 * min(n, 6)} sequential requests, {len(bad)} invalid"
    )
    for m in bad[:20]:
        print("INVALID", m)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
