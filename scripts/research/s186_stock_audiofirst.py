"""SPEC-186 proof: stock mlx-vlm 4-bit E4B fed exactly the ids the engine renders, audio-first.

    s186_stock_audiofirst.py --out F.json [--model DIR] [--clips libri.jsonl] [--limit 40] [--order-clip 032]

The engine renders media where the message put it (SPEC-177), so the served arm's [audio, text] message
renders audio-first. Stock mlx-vlm's gemma4 formatter appends the audio marker after the text (text-first),
which is how the 0.0505 stock WER was measured. This script closes the last gap of the innocence proof: it
renders the audio-first string with the engine's own template path, hands that exact string to stock
mlx-vlm's generate, and scores WER on (1) the s186-order clip (libri 032.wav) and (2) the first 40 libri
clips. gemma4's processor tokenizes the prompt as-is and never re-applies the chat template, so the string
is the id sequence the engine renders (capture asserted below).

If stock transcribes well audio-first (~0.05), the ids are not the problem and the fault is the engine's.
If stock collapses too (~0.12+), the 4-bit checkpoint is vulnerable to audio-first rendering and the
engine's arithmetic path stays innocent, as READY-S186 concluded.

Fails closed on: the audio-first render matching stock's (the confound would be gone), the fixed
text-first request no longer matching stock's render, the string reaching stock's processor not being
byte-identical to the engine's audio-first render, or the order clip not found exactly once.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def log(msg: str) -> None:
    print(f"[s186-af] {msg}", flush=True)


class _TextCapture:
    """Records the first ``text`` the processor class sees, to prove the string reaches it byte-identical."""

    def __init__(self, processor):
        self._cls = type(processor)
        self._orig = self._cls.__call__
        self.captured = None

    def __enter__(self):
        outer = self
        orig = self._orig

        def spy(proc_self, *args, **kwargs):
            if outer.captured is None:
                text = kwargs.get("text")
                if isinstance(text, list):
                    text = text[0] if len(text) == 1 else text
                outer.captured = text
            return orig(proc_self, *args, **kwargs)

        # mlx_vlm's process_inputs inspects the class __call__ signature to decide whether it may pass
        # the audio parameter; functools.wraps sets __wrapped__, so inspect.signature follows back to
        # the real signature instead of seeing (*args, **kwargs) and rejecting the audio.
        self._cls.__call__ = functools.wraps(orig)(spy)
        return self

    def __exit__(self, *exc):
        self._cls.__call__ = self._orig
        return False


def find_order_clip(rows: list[dict], stem: str) -> dict:
    """The one clip whose file stem is ``stem``; fails closed on zero or several."""
    hits = [r for r in rows if Path(r["file"]).stem == stem]
    if len(hits) != 1:
        raise SystemExit(
            f"order clip {stem!r}: {len(hits)} matches in the clip list, wanted exactly 1"
        )
    return hits[0]


def render_prompts(model_dir: str, processor, model_config, prompt: str):
    """(S_af, S_tf, S_stock): the engine's audio-first and text-first renders, and stock's text-first render."""
    from mlx_vlm.prompt_utils import apply_chat_template

    from yunshu_engine.engine import Engine

    tok = processor.tokenizer
    eng = Engine("/models/test")
    eng._tokenizer = tok
    eng._processor = tok

    def engine_render(content):
        return eng._apply_vlm_template_with_cache(
            [{"role": "user", "content": content}], enable_thinking=False, num_audios=1
        )

    audio = {"type": "input_audio", "input_audio": {"data": "DUMMY", "format": "wav"}}
    text = {"type": "text", "text": prompt}
    s_af = engine_render([audio, text])
    s_tf = engine_render([text, audio])
    s_stock = apply_chat_template(
        processor, model_config, prompt, num_audios=1, enable_thinking=False
    )
    return s_af, s_tf, s_stock, tok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    from yunshu_verify import paths

    ap.add_argument(
        "--model",
        default=str(paths.MODELS_PRIMARY / "mlx-community" / "gemma-4-e4b-it-4bit"),
    )
    ap.add_argument(
        "--clips", default=str(paths.BUILD_ROOT / "k-asr-data" / "libri.jsonl")
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--order-clip", default="032")
    args = ap.parse_args(argv)

    from gemma_audio_compare import PROMPT, score
    from mlx_vlm import generate, load

    clips = [json.loads(x) for x in Path(args.clips).read_text().splitlines()]
    order = find_order_clip(clips, args.order_clip)

    model, processor = load(args.model)
    s_af, s_tf, s_stock, tok = render_prompts(
        args.model, processor, model.config, PROMPT
    )

    def ids(text):
        return tok.encode(text, add_special_tokens=False)

    if ids(s_af) == ids(s_stock):
        raise SystemExit(
            "audio-first render matches stock's: the confound is gone, the proof is void"
        )
    if ids(s_tf) != ids(s_stock):
        raise SystemExit(
            "the fixed text-first request no longer matches stock's render"
        )
    marker = getattr(processor, "audio_token", "") or ""
    if not marker:
        raise SystemExit(
            "the processor carries no audio token to check the marker position against"
        )
    if s_af.index(marker) >= s_af.index(PROMPT):
        raise SystemExit(
            "the engine's audio-first render does not put the marker before the text"
        )
    if s_stock.index(marker) <= s_stock.index(PROMPT):
        raise SystemExit("stock's render does not put the marker after the text")
    log(
        "render parity: audio-first differs from stock, text-first matches, marker positions as expected"
    )

    def hear(prompt_text: str, clip: str):
        got = generate(
            model,
            processor,
            prompt_text,
            audio=[clip],
            max_tokens=200,
            temperature=0.0,
            verbose=False,
        )
        return getattr(got, "text", got)

    with _TextCapture(processor) as capture:
        hyp_order = hear(s_af, order["file"])
    if capture.captured != s_af:
        raise SystemExit(
            "the string that reached stock's processor is not the engine's audio-first render"
        )
    log(
        "capture: the processor received the engine's audio-first render byte-identically"
    )
    wer_order = round(score([{**order, "hyp": hyp_order}]), 4)
    log(f"order clip {args.order_clip}: wer {wer_order}")
    print("first", repr(hyp_order[:200]), flush=True)

    rows = []
    for i, clip in enumerate(clips[: args.limit]):
        rows.append({**clip, "hyp": hear(s_af, clip["file"])})
        if i == 0:
            print("first", repr(rows[0]["hyp"][:200]), flush=True)

    report = {
        "mode": "stock-audio-first",
        "model": args.model,
        "clips": len(rows),
        "wer": round(score(rows), 4),
        "order_clip": {"file": order["file"], "hyp": hyp_order, "wer": wer_order},
        "id_parity": {
            "audio_first_differs_from_stock": True,
            "text_first_matches_stock": True,
            "processor_received_engine_render": True,
            "marker_before_text_audio_first": True,
            "marker_after_text_stock": True,
        },
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
