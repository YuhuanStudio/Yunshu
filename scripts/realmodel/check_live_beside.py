"""Does a second model get its turn beside a live talk? The question the console's local helper depends on.

    check_live_beside.py --models DIR --model NAME --helper NAME --out RUN

One chat request to the helper, as one that can wait (``X-Yunshu-Class: background``, what the console's page sends)
and as an ordinary one: alone, beside a talk in which nothing is said, and beside one in which the model counts aloud.
``beside.json`` holds when its first words came, when it was over (or that it was not within the limit), and how the
talk fared: how long it spoke and its slowest second. Run through gpuq. Never connects to an external server.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from scripts.realmodel import check_live_conversation as live  # noqa: E402

LIMIT_S = 120.0
QUESTION = "一個水池有兩個進水管，甲管六小時注滿，乙管三小時注滿。兩管一起開幾小時注滿？請說明。"


async def one_request(
    url: str, model: str, kind: str, limit_s: float = LIMIT_S
) -> dict:
    """One streamed chat request of a class: when its first words came and when it was over, or that it never was."""
    import httpx

    began = time.monotonic()
    result: dict = dict(
        kind=kind, first_s=None, done_s=None, pieces=0, queue_reasons=[]
    )
    body = dict(
        model=model,
        stream=True,
        max_tokens=200,
        temperature=0,
        enable_thinking=False,
        messages=[dict(role="user", content=QUESTION)],
    )
    try:
        async with asyncio.timeout(limit_s):
            async with httpx.AsyncClient(
                base_url=url, timeout=limit_s, trust_env=False
            ) as client:
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json=body,
                    headers={"X-Yunshu-Class": kind},
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        waiting = re.findall(r'"queue_reason": ?"(\w+)"', line)
                        result["queue_reasons"] = sorted(
                            {*result["queue_reasons"], *waiting}
                        )
                        if not line.startswith("data: ") or line[6:] == "[DONE]":
                            continue
                        choices = json.loads(line[6:]).get("choices") or []
                        if choices and (choices[0].get("delta") or {}).get("content"):
                            result["pieces"] += 1
                            if result["first_s"] is None:
                                result["first_s"] = round(time.monotonic() - began, 2)
        result["done_s"] = round(time.monotonic() - began, 2)
    except TimeoutError:
        result["never_within_s"] = limit_s
    except httpx.HTTPError as exc:
        result["failed"] = f"{type(exc).__name__}: {exc}"
    return result


async def measure(url: str, model: str, helper: str, out: Path):
    import httpx

    async with httpx.AsyncClient(base_url=url, timeout=900, trust_env=False) as client:
        for name in (model, helper):
            (
                await client.post("/v1/models/load", json=dict(model=name))
            ).raise_for_status()
    await one_request(url, helper, "interactive")  # warm
    specs = {
        "quiet talk": live.data.talk("quiet", [], [("no_errors",)], seconds=150),
        "spoken talk": live.data.talk(
            "spoken",
            [
                live.data.person(
                    "ask", "請從一慢慢數到一百，不要停。", live.data.TW, at=1.5
                )
            ],
            [("no_errors",)],
            instructions=live.data.LONG,
            seconds=150,
        ),
    }
    results: list = []

    def keep(row):
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        (out / "beside.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n"
        )

    for kind in ("background", "interactive"):
        keep(dict(beside="nothing", **await one_request(url, helper, kind)))
    for name, spec in specs.items():
        for kind in ("background", "interactive"):
            talk = asyncio.create_task(
                live.hold(url, model, spec, out, f"beside-{spec['name']}-{kind}")
            )
            await asyncio.sleep(
                20
            )  # the talk is open; the spoken one is well into its counting
            row = await one_request(url, helper, kind)
            record = await talk
            spoke = sum(s["end"] - s["start"] for s in record["speech"])
            keep(
                dict(
                    beside=name,
                    **row,
                    talk_spoke_s=round(spoke, 1),
                    step_ms_max=record["step_ms_max"],
                    talk_errors=record["errors"][:3],
                )
            )


@contextlib.contextmanager
def several(models: Path, out: Path):
    """This checkout's engine over a models directory, on a test port, with the duplex gate open (check_duplex.serve)."""
    import httpx

    from yunshu_verify.hermetic import server_env

    port = live.free_port()
    command = [
        sys.executable,
        str(Path(live.__file__).resolve()),
        "--serve",
        "--model",
        str(models),
        "--out",
        str(out),
    ]
    command += ["--port", str(port)]
    declared = dict(
        PYTHONPATH=str(ROOT / "python"),
        YUNSHU_MODELS_DIR=str(models.resolve()),
        YUNSHU_AUTH_DISABLED="true",
        YUNSHU_APC_DISK="0",
    )
    with (out / "server.log").open("ab") as log:
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            env=server_env(declared=declared),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        url = f"http://127.0.0.1:{port}"
        try:
            with httpx.Client(base_url=url, timeout=60, trust_env=False) as client:
                deadline = time.monotonic() + 600
                while True:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(
                            "the isolated engine did not start; see server.log"
                        )
                    try:
                        client.get("/v1/models").raise_for_status()
                        break
                    except httpx.HTTPError:
                        time.sleep(1)
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()  # only the child this script started
                proc.wait(timeout=30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", required=True, type=Path, help="directory holding both checkpoints"
    )
    parser.add_argument(
        "--model", required=True, help="name of the full-duplex checkpoint in it"
    )
    parser.add_argument(
        "--helper", required=True, help="name of the helper checkpoint in it"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    for name in (args.model, args.helper):
        if not (args.models / name).is_dir():
            parser.error(f"{name} is not a checkpoint of {args.models} (no downloads)")
    args.out.mkdir(parents=True, exist_ok=True)
    with several(args.models, args.out) as url:
        asyncio.run(measure(url, args.model, args.helper, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
