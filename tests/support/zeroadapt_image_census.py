"""Zero-adaptation image census (pilot): a tiny random-weight VLM with its image processor, served through the real gateway on CPU,
asked about a 2x2 image. Cells: load, describe (a reply for an image part), stream (frames well formed, text equal to the non-streamed
reply), apc (the second identical image request hits the prefix cache under its image key and answers the same), concurrent (three
different images together answer what each does alone), no5xx.

Pilot scope: Qwen2-VL-style processors (``Qwen2VLImageProcessor`` + the Qwen tokenizer's vision tokens + a template with image parts),
here the Qwen3.5 tiny of ``tests/support/cpu_models.py``. A family needs its own processor files, special-token ids that match its config
and a chat template that renders image parts; see ``FAMILIES`` for the ones built so far."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

CELLS = ("load", "describe", "stream", "apc", "concurrent", "no5xx")


def png_data_url(rgb: tuple[int, int, int]) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (2, 2), rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_qwen3_5(out: Path) -> None:
    """The Qwen3.5 tiny VLM + the Qwen2-VL-style image processor files its checkpoint would ship."""
    from transformers import AutoTokenizer

    from tests.support.cpu_models import build_qwen35_dir

    build_qwen35_dir(out)
    # the Qwen2 vocabulary the tests ship has no vision tokens: add them and point the config's ids at them
    tok = AutoTokenizer.from_pretrained(str(out))
    names = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    tok.add_special_tokens({"additional_special_tokens": [*tok.all_special_tokens, *names]})
    tok.save_pretrained(str(out))
    ids = {n: int(tok.convert_tokens_to_ids(n)) for n in names}
    cfg = json.loads((out / "config.json").read_text())
    cfg.update(
        vision_start_token_id=ids["<|vision_start|>"],
        vision_end_token_id=ids["<|vision_end|>"],
        image_token_id=ids["<|image_pad|>"],
        video_token_id=ids["<|video_pad|>"],
    )
    (out / "config.json").write_text(json.dumps(cfg))
    (out / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "Qwen2VLImageProcessor",
                "do_resize": True,
                "do_rescale": True,
                "do_normalize": True,
                "do_convert_rgb": True,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "patch_size": 14,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "min_pixels": 784,
                "max_pixels": 100000,
                "size": {"shortest_edge": 784, "longest_edge": 100000},
            }
        )
    )
    (out / "processor_config.json").write_text(json.dumps({"processor_class": "Qwen3VLProcessor"}))


FAMILIES = {"qwen3_5": build_qwen3_5}


def _msg(rgb: tuple[int, int, int], question: str = "Describe the image carefully. " * 14) -> list[dict]:  # long enough to cross the 64-token checkpoint grid
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": png_data_url(rgb)}},
                {"type": "text", "text": question},
            ],
        }
    ]


def run_cells(out: Path) -> dict[str, tuple[str, str]]:
    import concurrent.futures

    import pytest

    from tests.support.cpu_serve import (
        cached_tokens,
        chat,
        install_cpu_bitmask,
        serve,
        sse_events,
    )

    result: dict[str, tuple[str, str]] = {}
    statuses: list[int] = []

    def ask(client, rgb, **kw):
        r = chat(client, _msg(rgb), max_tokens=6, **kw)
        statuses.append(r.status_code)
        return r

    def text(r) -> str:
        return r.json()["choices"][0]["message"].get("content") or ""

    def cell(name: str, fn) -> None:
        try:
            got = fn()
            result[name] = got if isinstance(got, tuple) else ("pass", "")
        except Exception as exc:  # noqa: BLE001
            result[name] = ("fail", repr(exc)[:240])

    mp = pytest.MonkeyPatch()
    install_cpu_bitmask(mp)
    from yunshu_engine import memory_admission

    mp.setattr(memory_admission, "PREFILL_STEP", 64)
    try:
        with serve(out, YUNSHU_APC_DISK=0) as (client, _engine):
            result["load"] = ("pass", "")
            proc = getattr(_engine, "_processor", None)
            result["processor"] = (
                "pass",
                f"{type(proc).__name__} image_processor={type(getattr(proc, 'image_processor', None)).__name__} "
                f"tokenizer={type(getattr(proc, 'tokenizer', None)).__name__}",
            )
            ref: dict[str, str] = {}

            def c_describe():
                r = ask(client, (255, 0, 0))
                if r.status_code != 200:
                    tpl = _engine._tokenizer.apply_chat_template(_msg((255, 0, 0)), tokenize=False, add_generation_prompt=True)
                    raise AssertionError(f"{r.status_code}: prompt {tpl[:160]!r} processor {result['processor'][1]}")
                ref["red"] = text(r)

            def c_stream():
                r = ask(client, (255, 0, 0), stream=True)
                assert r.status_code == 200, r.text[:240]
                got = "".join((e["choices"][0]["delta"].get("content") or "") for e in sse_events(r) if e["choices"])
                assert got == ref.get("red", got), f"stream {got!r} != non-stream {ref.get('red')!r}"

            def c_apc():
                a, b = ask(client, (0, 255, 0)), ask(client, (0, 255, 0))
                assert a.status_code == b.status_code == 200, (a.text[:200], b.text[:200])
                assert text(a) == text(b), f"cold {text(a)!r} != warm {text(b)!r}"
                if cached_tokens(b) <= 0:
                    control = [
                        cached_tokens(chat(client, [{"role": "user", "content": "The quick brown fox jumps. " * 16}], max_tokens=4))
                        for _ in range(2)
                    ]  # the same model on a text prompt of the same length: does its cache work at all here?
                    third = cached_tokens(ask(client, (0, 255, 0)))
                    stats = _engine.get_stats()
                    apc = stats.get("apc") or {}
                    mgr = _engine._apc_backend
                    held = sorted(
                        (len(e.token_ids), int(e.extra_hash) % 100000) for e in list(getattr(mgr, "_exact_cache", {}).values())
                    )
                    media_ids = sorted(getattr(getattr(_engine._batch_runner, "driver", None), "_media_ids", ()) or ())
                    return (
                        "fail",
                        f"the second identical image request hit no prefix cache; refusal {stats.get('apc_refusal')!r}; "
                        f"apc {({k: apc.get(k) for k in ('entries', 'exact_entries', 'hits', 'misses', 'stores', 'memory_skips', 'media_keyed')})}; "
                        f"held (len, salt%1e5) {held}; media ids {media_ids}; x_yunshu {json.dumps(b.json().get('x_yunshu'), default=str)[:600]}; prompt_tokens {a.json()['usage']['prompt_tokens']}; text control cached {control}; third image request cached {third}",
                    )
                c = ask(client, (0, 0, 255))  # another image: its own key, no hit on the green one's image tokens
                assert c.status_code == 200

            def c_concurrent():
                images = [(10, 20, 30), (200, 100, 50), (90, 90, 250)]
                solo = [text(ask(client, rgb)) for rgb in images]
                with concurrent.futures.ThreadPoolExecutor(3) as ex:
                    together = [text(r) for r in ex.map(lambda rgb: ask(client, rgb), images)]
                assert solo == together, f"solo {solo!r} != concurrent {together!r}"

            def c_no5xx():
                bad = [c for c in statuses if c >= 500]
                assert not bad, f"{len(bad)} of {len(statuses)} requests answered 5xx: {bad[:5]}"

            for name, fn in (("describe", c_describe), ("stream", c_stream), ("apc", c_apc), ("concurrent", c_concurrent), ("no5xx", c_no5xx)):
                cell(name, fn)
    except Exception as exc:  # noqa: BLE001
        result.setdefault("load", ("fail", repr(exc)[:240]))
    finally:
        mp.undo()
    for name in CELLS:
        result.setdefault(name, ("fail" if result["load"][0] == "fail" else "na", "not run"))
    return result


def judge(family: str, out: Path) -> dict[str, Any]:
    try:
        FAMILIES[family](out)
    except Exception as exc:  # noqa: BLE001
        return {"status": "untested", "msg": repr(exc)[:240]}
    cells = run_cells(out)
    ok = all(state in ("pass", "na") for state, _ in cells.values())
    return {"status": "pass" if ok else "fail", "cells": cells}


if __name__ == "__main__":
    import tempfile

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    for family in sys.argv[1:] or sorted(FAMILIES):
        with tempfile.TemporaryDirectory(prefix=f"zeroadapt-img-{family}-") as d:
            print(f"IMAGE {family} " + json.dumps(judge(family, Path(d) / family)), flush=True)
