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

CELLS = (
    "load",
    "describe",
    "stream",
    "apc",
    "concurrent",
    "reference",
    "no_dropped",
    "no5xx",
)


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
    from tests.support.zeroadapt_reference import scale_init_file

    # a sane init: finite logits for the stock reference
    scale_init_file(out / "model.safetensors")
    # the Qwen2 vocabulary the tests ship has no vision tokens: add them and point the config's ids at them
    tok = AutoTokenizer.from_pretrained(str(out))
    names = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    tok.add_special_tokens(
        {"additional_special_tokens": [*tok.all_special_tokens, *names]}
    )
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
    (out / "processor_config.json").write_text(
        json.dumps({"processor_class": "Qwen3VLProcessor"})
    )


def _qwen_vl_dir(
    out: Path,
    model_type: str,
    text_type: str,
    processor_class: str,
    vision: dict | None = None,
    text_extra: dict | None = None,
    flat: bool = False,
) -> None:
    """A tiny Qwen3-VL-layout VLM built from the mlx-vlm classes of ``model_type`` (vision tower included), with the Qwen2-VL-style
    image processor files, the Qwen tokenizer plus the vision tokens, and the weights of the whole model."""
    import importlib

    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_vlm.utils import update_module_configs
    from transformers import AutoTokenizer

    from tests.support.cpu_models import build_tokenizer

    mod = importlib.import_module(f"mlx_vlm.models.{model_type}")
    cfg_mod = importlib.import_module(f"mlx_vlm.models.{model_type}.config")
    out.mkdir(parents=True, exist_ok=True)
    tok = build_tokenizer(out, template="qwen35")
    names = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    tok.add_special_tokens(
        {"additional_special_tokens": [*tok.all_special_tokens, *names]}
    )
    tok.save_pretrained(str(out))
    tok = AutoTokenizer.from_pretrained(str(out))
    ids = {n: int(tok.convert_tokens_to_ids(n)) for n in names}
    vocab = 152064
    cfg = dict(
        model_type=model_type,
        image_token_id=ids["<|image_pad|>"],
        video_token_id=ids["<|video_pad|>"],
        vision_start_token_id=ids["<|vision_start|>"],
        vision_end_token_id=ids["<|vision_end|>"],
        eos_token_id=151645,
        vocab_size=vocab,
        tie_word_embeddings=False,
        text_config={
            **dict(
            model_type=text_type, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6, vocab_size=vocab, max_position_embeddings=4096,
            rope_theta=100000, rope_scaling={"rope_type": "default", "mrope_section": [12, 10, 10]}, tie_word_embeddings=False,
            eos_token_id=151645,
            ),
            **(text_extra or {}),
        },
        vision_config=vision
        or dict(
            model_type=model_type, depth=1, hidden_size=64, intermediate_size=128, out_hidden_size=256, num_heads=2, patch_size=14,
            spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64, in_channels=3, deepstack_visual_indexes=[],
        ),
    )  # fmt: skip
    mx.random.seed(0)
    model = mod.Model(
        update_module_configs(
            cfg_mod.ModelConfig.from_dict(json.loads(json.dumps(cfg))),
            mod,
            cfg,
            ["text", "vision"],
        )
    )
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    # the original Qwen2-VL layout on disk: every text field at the top level, no text_config (mlx-vlm rebuilds it)
    if flat:
        text = dict(cfg.pop("text_config"))
        text.pop("model_type", None)
        cfg.update(text)
    (out / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(
        str(out / "model.safetensors"),
        dict(tree_flatten(model.parameters())),
        metadata={"format": "mlx"},
    )
    (out / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "Qwen2VLImageProcessor", "do_resize": True, "do_rescale": True, "do_normalize": True,
                "do_convert_rgb": True, "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "patch_size": 14, "temporal_patch_size": 2,
                "merge_size": 2, "min_pixels": 784, "max_pixels": 100000, "size": {"shortest_edge": 784, "longest_edge": 100000},
            }
        )
    )  # fmt: skip
    (out / "processor_config.json").write_text(
        json.dumps({"processor_class": processor_class})
    )


def build_qwen3_vl(out: Path) -> None:
    _qwen_vl_dir(out, "qwen3_vl", "qwen3_vl_text", "Qwen3VLProcessor")


def build_qwen3_vl_moe(out: Path) -> None:
    _qwen_vl_dir(
        out, "qwen3_vl_moe", "qwen3_vl_moe_text", "Qwen3VLProcessor",
        text_extra=dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True),
    )  # fmt: skip


def build_qwen2_vl(out: Path) -> None:
    _qwen_vl_dir(
        out, "qwen2_vl", "qwen2_vl", "Qwen2VLProcessor",
        vision=dict(model_type="qwen2_vl", depth=1, embed_dim=64, hidden_size=256, num_heads=2, mlp_ratio=2, patch_size=14,
                    spatial_merge_size=2, temporal_patch_size=2, in_channels=3),
        text_extra=dict(rope_scaling={"type": "mrope", "mrope_section": [12, 10, 10]}),
        flat=True,
    )  # fmt: skip


def build_qwen2_5_vl(out: Path) -> None:
    _qwen_vl_dir(
        out, "qwen2_5_vl", "qwen2_5_vl", "Qwen2_5_VLProcessor",
        vision=dict(model_type="qwen2_5_vl", depth=1, hidden_size=64, intermediate_size=128, out_hidden_size=256, num_heads=2,
                    patch_size=14, spatial_merge_size=2, temporal_patch_size=2, window_size=56, fullatt_block_indexes=[0]),
        text_extra=dict(rope_scaling={"type": "mrope", "mrope_section": [12, 10, 10]}),
        flat=True,
    )  # fmt: skip


FAMILIES = {
    "qwen3_5": build_qwen3_5,
    "qwen3_vl": build_qwen3_vl,
    "qwen3_vl_moe": build_qwen3_vl_moe,
    "qwen2_vl": build_qwen2_vl,
    "qwen2_5_vl": build_qwen2_5_vl,
}


def _msg(
    rgb: tuple[int, int, int], question: str = "Describe the image carefully. " * 14
) -> list[dict]:  # long enough to cross the 64-token checkpoint grid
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

    import logging

    logs: list[str] = []

    class _Grab(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            text = record.getMessage()[:300]
            if record.exc_info and record.exc_info[1] is not None:
                import traceback

                frames = traceback.extract_tb(record.exc_info[2])[-3:]
                text += (
                    " ["
                    + " <- ".join(
                        f"{Path(f.filename).name}:{f.lineno}:{f.name}"
                        for f in reversed(frames)
                    )
                    + "]"
                )
            logs.append(text)

    grab = _Grab(level=logging.WARNING)
    logging.getLogger().addHandler(grab)
    mp = pytest.MonkeyPatch()
    install_cpu_bitmask(mp)
    from yunshu_engine import memory_admission

    mp.setattr(memory_admission, "PREFILL_STEP", 64)
    try:
        with serve(out, YUNSHU_APC_DISK=0) as (client, _engine):
            if _engine is None:
                raise RuntimeError(
                    f"load failed: {str(getattr(client.app.state, 'load_error', ''))[-300:]} LOG {logs[-3:]}"
                )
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
                    tpl = _engine._tokenizer.apply_chat_template(
                        _msg((255, 0, 0)), tokenize=False, add_generation_prompt=True
                    )
                    raise AssertionError(
                        f"{r.status_code}: prompt {tpl[:160]!r} processor {result['processor'][1]}"
                    )
                ref["red"] = text(r)

            def c_stream():
                r = ask(client, (255, 0, 0), stream=True)
                assert r.status_code == 200, r.text[:240]
                got = "".join(
                    (e["choices"][0]["delta"].get("content") or "")
                    for e in sse_events(r)
                    if e["choices"]
                )
                assert got == ref.get("red", got), (
                    f"stream {got!r} != non-stream {ref.get('red')!r}"
                )

            def c_apc():
                """Same image twice: the second hits the checkpoint under its image key; another image does not.

                The engine restores a media checkpoint only when a measured cost model says it beats re-prefilling (a tiny CPU model's
                prefill always wins, so a trained model skips: ``media_restore_cost.skips``). The cost model is reset before the repeat
                so the cell judges the keys and the checkpoint plan, not that policy; a skip is reported when it is the answer."""
                from yunshu_engine.apc_restore_cost import MediaRestoreCost

                mgr = _engine._apc_backend
                a = ask(client, (0, 255, 0))
                mgr.media_restore_cost = (
                    MediaRestoreCost()
                )  # untrained: a restore is worth it
                b = ask(client, (0, 255, 0))
                assert a.status_code == b.status_code == 200, (
                    a.text[:200],
                    b.text[:200],
                )
                assert text(a) == text(b), f"cold {text(a)!r} != warm {text(b)!r}"
                prompt = a.json()["usage"]["prompt_tokens"]
                if cached_tokens(b) < 32:
                    return (
                        "fail",
                        f"the second identical image request cached {cached_tokens(b)} of {prompt} prompt tokens, skips {mgr.media_restore_cost.skips}",
                    )
                mgr.media_restore_cost = MediaRestoreCost()
                c = ask(
                    client, (0, 0, 255)
                )  # another image: its own key, nothing to reuse
                assert c.status_code == 200
                assert cached_tokens(c) == 0, (
                    f"a different image reused {cached_tokens(c)} tokens"
                )

            def c_concurrent():
                images = [(10, 20, 30), (200, 100, 50), (90, 90, 250)]
                solo = [text(ask(client, rgb)) for rgb in images]
                with concurrent.futures.ThreadPoolExecutor(3) as ex:
                    together = [
                        text(r) for r in ex.map(lambda rgb: ask(client, rgb), images)
                    ]
                assert solo == together, f"solo {solo!r} != concurrent {together!r}"

            def c_no_dropped():
                from tests.support import zeroadapt_reference as ref

                return ref.dropped_weights_cell(_engine)

            def c_reference():
                import base64
                import tempfile

                from tests.support import zeroadapt_reference as ref

                url = png_data_url((255, 0, 0))
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
                    fh.write(base64.b64decode(url.split(",", 1)[1]))
                prompts = {
                    "short image prompt": _msg((255, 0, 0), "Describe the image."),
                    "long image prompt": _msg(
                        (255, 0, 0), "Describe the image carefully. " * 14
                    ),
                    "text-only prompt": [
                        {
                            "role": "user",
                            "content": "The quick brown fox jumps over the lazy dog. "
                            * 8,
                        }
                    ],
                }
                bare = {
                    name: [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": m[0]["content"][1]["text"]},
                            ],
                        }
                    ]
                    for name, m in prompts.items()
                    if isinstance(m[0]["content"], list)
                }
                return ref.reference_cell(
                    client,
                    out,
                    prompts,
                    image_path=fh.name,
                    template_prompts=bare,
                    engine=_engine,
                )

            def c_no5xx():
                bad = [c for c in statuses if c >= 500]
                assert not bad, (
                    f"{len(bad)} of {len(statuses)} requests answered 5xx: {bad[:5]}"
                )

            for name, fn in (
                ("describe", c_describe),
                ("stream", c_stream),
                ("apc", c_apc),
                ("concurrent", c_concurrent),
                ("reference", c_reference),
                ("no_dropped", c_no_dropped),
                ("no5xx", c_no5xx),
            ):
                cell(name, fn)
    except Exception as exc:  # noqa: BLE001
        result.setdefault("load", ("fail", repr(exc)[:240]))
    finally:
        mp.undo()
    for name in CELLS:
        result.setdefault(
            name, ("fail" if result["load"][0] == "fail" else "na", "not run")
        )
    return result


def judge(family: str, out: Path) -> dict[str, Any]:
    try:
        FAMILIES[family](out)
    except Exception as exc:  # noqa: BLE001
        return {"status": "untested", "msg": repr(exc)[:240]}
    cells = run_cells(out)
    if cells.get("reference", ("", ""))[0] == "na" and "NaN" in cells["reference"][1]:
        from tests.support.zeroadapt_reference import scale_init_file

        # stock mlx-vlm overflowed on the random init: a sane init, then every cell again
        scale_init_file(out / "model.safetensors")
        cells = run_cells(out)
    ok = all(state in ("pass", "na") for state, _ in cells.values())
    return {"status": "pass" if ok else "fail", "cells": cells}


if __name__ == "__main__":
    import tempfile

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    for family in sys.argv[1:] or sorted(FAMILIES):
        with tempfile.TemporaryDirectory(prefix=f"zeroadapt-img-{family}-") as d:
            print(
                f"IMAGE {family} " + json.dumps(judge(family, Path(d) / family)),
                flush=True,
            )
