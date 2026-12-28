"""SPEC-177 item 1: our rendered ids vs the model's own chat template, every family.

CPU only — tokenizers, templates and processors, no weights, no MLX. For every
family that takes audio or pictures, five cases (text+one medium, medium+text,
two media, a system message, a second turn) are rendered three ways:

* engine  — the production path: OpenAI-style messages through
  PromptMixin._apply_vlm_template_with_cache, then tokenized with
  ``add_special_tokens=True`` (what batch_runner passes today) and ``=False``.
* template — the model's own chat template (transformers apply_chat_template)
  on the same conversation in the template's native part form, with the
  template's default and with ``add_special_tokens=True``.
* mlx-vlm — prompt_utils.apply_chat_template (the stock arm of SPEC-158),
  tokenized with ``add_special_tokens=False`` ("no extra specials").

Every cell reports EQ / ORDER (same multiset, different position) / DIFF (with
the tokens each side has extra), so the repair rule of item 2 has the table it
needs: where the order departs from the message, and who owns the specials.
Vision-only families also get an audio probe: a template that cannot express
audio is named with the reason.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import types
from collections import Counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# --- stub mlx before anything imports the engine ---------------------------
import importlib.machinery
import importlib.util

for _name in ("mlx", "mlx.core", "mlx.nn", "mlx.nn.layers"):
    _m = types.ModuleType(_name)
    _m.__spec__ = importlib.machinery.ModuleSpec(_name, None)
    _m.__path__ = []
    if _name == "mlx.core":
        _m.array = lambda x, **kw: x
        _m.asnumpy = lambda x: x
    sys.modules.setdefault(_name, _m)
sys.modules["mlx"].core = sys.modules["mlx.core"]
sys.modules["mlx.nn"].layers = sys.modules["mlx.nn.layers"]


# mlx-vlm's prompt_utils is stdlib-only at top level; load the file directly
# (the package __init__ pulls mlx.utils, which the stub does not provide).
# The file is located from the running interpreter — never a hardcoded path.
def _find_prompt_utils():
    spec = importlib.machinery.PathFinder().find_spec("mlx_vlm")
    if spec and spec.submodule_search_locations:
        p = (
            pathlib.Path(next(iter(spec.submodule_search_locations)))
            / "prompt_utils.py"
        )
        if p.exists():
            return p
    for root in (pathlib.Path(sys.prefix), pathlib.Path(sys.executable).parent.parent):
        for p in sorted(
            root.glob("lib/python3*/site-packages/mlx_vlm/prompt_utils.py")
        ):
            return p
    raise SystemExit("mlx_vlm prompt_utils.py not found near the running interpreter")


_spec = importlib.util.spec_from_file_location(
    "s177_prompt_utils", str(_find_prompt_utils())
)
pu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pu)

from yunshu_engine.engine_prompt import PromptMixin

IMG = "/Volumes/P5Plus/yunshu-build/rsi/console-look-shots/diag-ok-1440-light.png"
PROMPT = "Describe exactly what you see / hear."
# media placeholder of any family (gemma <|audio|>, qwen-omni <｜audio_pad｜> with the fullwidth bar, …)
_MEDIA_TOKEN_RE = re.compile(
    r"<\|｜?[^<>\s]*(?:image|img|audio|video|vision)[^<>\s]*\|｜?>|\[(?:IMG|AUDIO)\]",
    re.IGNORECASE,
)

# (label, path or None, takes_audio, trust_remote_code)
FAMILIES = [
    (
        "gemma-4-e4b",
        "/Volumes/P5Plus/models/mlx-community/gemma-4-e4b-it-4bit",
        True,
        False,
    ),
    ("gemma-4-e2b", "/Volumes/P5Plus/models/gemma-4-e2b-it-4bit", True, False),
    (
        "gemma-3n",
        None,
        True,
        False,
    ),  # gated: no checkpoint on any disk — left for the user
    (
        "qwen3-omni",
        "/Volumes/P5Plus/models/Qwen3-Omni-30B-A3B-Instruct-4bit",
        True,
        False,
    ),
    (
        "nemotron-omni",
        "/Volumes/Micron/models/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit",
        True,
        False,
    ),
    ("qwen3.5", "/Volumes/P5Plus/models/Qwen3.5-0.8B-MLX-bf16", False, False),
    (
        "qwen4",
        "/Volumes/P5Plus/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        False,
        True,
    ),
    (
        "granite-vision",
        "/Volumes/P5Plus/models/mlx-community/granite-4.0-3b-vision-4bit",
        False,
        False,
    ),
    ("glm-ocr", "/Volumes/P5Plus/models/GLM-OCR-bf16", False, False),
    ("lfm2-vl", "/Volumes/Micron/models/tiny/lfm2_vl", False, False),
]

# mlx-vlm's own ownership rule (utils.should_add_special_tokens): these families'
# templates write the specials themselves, so prepare_inputs must not add them.
TEMPLATE_OWNS_MARKERS = {"gemma3", "gemma3n", "gemma4", "gemma4_unified", "laguna"}


class _Cache:
    def get_template_text(self, key):
        return None

    def put_template_text(self, key, text):
        pass


class Host(PromptMixin):
    def __init__(self, processor, tokenizer, config, label):
        self._config = config
        self._processor = processor
        self._tokenizer = tokenizer
        self.tokenizer = tokenizer
        self._text_prompt_cache = _Cache()
        self._model_default_thinking = False
        self._reasoning_markers = lambda *a, **k: None
        self._native_video_for = lambda messages: False
        self._label = label

    @property
    def model_name(self):
        return self._label


def t(s):
    return {"type": "text", "text": s}


AUDIO_OAI = {"type": "input_audio", "input_audio": {"data": "DUMMY", "format": "wav"}}
IMG_OAI = {"type": "image_url", "image_url": {"url": f"file://{IMG}"}}
AUDIO_NATIVE = {"type": "audio"}
IMG_NATIVE = {"type": "image"}


def user(*parts):
    # a single string stays a string: a list-of-one-string makes the jinja read
    # ``item['type']`` off a str (string indices must be integers)
    if len(parts) == 1 and isinstance(parts[0], str):
        return {"role": "user", "content": parts[0]}
    return {"role": "user", "content": list(parts)}


def cases(takes_audio):
    """(name, openai messages, native messages, n_audio, n_image) per case."""
    m_oai = AUDIO_OAI if takes_audio else IMG_OAI
    m_nat = AUDIO_NATIVE if takes_audio else IMG_NATIVE
    out = [
        (
            "text+medium",
            [user(t(PROMPT), m_oai)],
            [user(t(PROMPT), m_nat)],
            1 if takes_audio else 0,
            0 if takes_audio else 1,
        ),
        (
            "medium+text",
            [user(m_oai, t(PROMPT))],
            [user(m_nat, t(PROMPT))],
            1 if takes_audio else 0,
            0 if takes_audio else 1,
        ),
        (
            "system+medium",
            [{"role": "system", "content": "You are helpful."}, user(t(PROMPT), m_oai)],
            [{"role": "system", "content": "You are helpful."}, user(t(PROMPT), m_nat)],
            1 if takes_audio else 0,
            0 if takes_audio else 1,
        ),
        (
            "second-turn",
            [
                user("Hello"),
                {"role": "assistant", "content": "Hi!"},
                user(t(PROMPT), m_oai),
            ],
            [
                user("Hello"),
                {"role": "assistant", "content": "Hi!"},
                user(t(PROMPT), m_nat),
            ],
            1 if takes_audio else 0,
            0 if takes_audio else 1,
        ),
    ]
    if takes_audio:
        two_oai = [user(AUDIO_OAI, t("compare"), IMG_OAI)]
        two_nat = [user(AUDIO_NATIVE, t("compare"), IMG_NATIVE)]
        out.append(("two-media", two_oai, two_nat, 1, 1))
    else:
        two_oai = [user(IMG_OAI, t("compare"), IMG_OAI)]
        two_nat = [user(IMG_NATIVE, t("compare"), IMG_NATIVE)]
        out.append(("two-media", two_oai, two_nat, 0, 2))
    if not takes_audio:
        # the audio probe: a vision-only family's template cannot express audio
        out.append(
            (
                "AUDIO-probe",
                [user(AUDIO_OAI, t(PROMPT))],
                [user(AUDIO_NATIVE, t(PROMPT))],
                1,
                0,
            )
        )
    return out


def row(batch):
    b = list(batch)
    while b and isinstance(b[0], (list, tuple)):
        b = list(b[0])
    return b


def call_tok(tok, text, add_special):
    """(True, ids) or (False, error) — a result is never bare text."""
    try:
        return True, row(tok(text, add_special_tokens=add_special)["input_ids"])
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e)[:60]}"


def call_template(proc, msgs):
    """The model's own render, as text (tokenize=False: the processor's
    tokenize=True path validates placeholder counts against media inputs, which
    this table deliberately does not pass — both arms tokenize the text alike).
    Thinking off, like the engine arm; retried without the switch when the
    template does not take it."""
    for kw in (
        {"enable_thinking": False},
        {},
    ):
        try:
            return True, proc.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, **kw
            )
        except TypeError:
            continue
        except Exception as e:  # noqa: BLE001
            return False, f"{type(e).__name__}: {str(e)[:60]}"
    return False, "template rejected the call"


def dec(tok, ids):
    try:
        return [tok.convert_ids_to_tokens(i) for i in ids[:6]]
    except Exception:  # noqa: BLE001
        return ids[:6]


def classify_text(a, b):
    """(ok, value) pairs: EQ / text@i with the two sides around the first difference."""
    if not a[0] or not b[0]:
        side = "A" if not a[0] else "B"
        return f"ERR({side}: {a[1] if not a[0] else b[1]})"
    a, b = a[1], b[1]
    if a == b:
        return "EQ"
    i = next(
        (k for k, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
        min(len(a), len(b)),
    )
    return (
        f"text@{i} len {len(a)}v{len(b)}\n"
        f"{'':16s}A …{a[max(0, i - 24) : i + 36]!r}\n"
        f"{'':16s}B …{b[max(0, i - 24) : i + 36]!r}"
    )


def classify(tok, a, b):
    """(ok, value) pairs: EQ / ORDER@i / DIFF with the tokens each side has extra."""
    if not a[0] or not b[0]:
        side = "A" if not a[0] else "B"
        return f"ERR({side}: {a[1] if not a[0] else b[1]})"
    a, b = a[1], b[1]
    if a == b:
        return "EQ"
    if sorted(a) == sorted(b):
        i = next(
            (k for k, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
            min(len(a), len(b)),
        )
        return f"ORDER@{i} (len {len(a)}={len(b)})"
    ca, cb = Counter(a), Counter(b)
    extra = list((ca - cb).elements())[:4]
    missing = list((cb - ca).elements())[:4]
    return f"DIFF len {len(a)}v{len(b)}; +A {dec(tok, extra)}; +B {dec(tok, missing)}"


def run_family(label, path, takes_audio, trust):
    print(f"\n=== {label} ===")
    if path is None:
        print("  checkpoint gated / not on disk — left for the user (no table row)")
        return
    from transformers import AutoProcessor

    with open(f"{path}/config.json") as f:
        config = json.load(f)
    try:
        proc = AutoProcessor.from_pretrained(path, trust_remote_code=trust)
    except Exception as e:  # noqa: BLE001
        print(f"  processor load FAILED: {type(e).__name__}: {str(e)[:120]}")
        return
    tok = getattr(proc, "tokenizer", None) or proc
    owns = config.get("model_type", "") in TEMPLATE_OWNS_MARKERS
    print(
        f"  model_type={config.get('model_type')}  template_owns_markers={owns}"
        f"  processor={type(proc).__name__}  tokenizer={type(tok).__name__}"
    )
    host = Host(proc, tok, config, label)

    for name, oai, nat, na, ni in cases(takes_audio):
        try:
            eng_text = (
                True,
                host._apply_vlm_template_with_cache(
                    oai, enable_thinking=False, num_audios=na
                ),
            )
        except Exception as e:  # noqa: BLE001
            print(
                f"  {name:14s} engine render FAILED: {type(e).__name__}: {str(e)[:90]}"
            )
            continue
        eng_true = call_tok(tok, eng_text[1], True)
        eng_false = call_tok(tok, eng_text[1], False)
        tpl_text = call_template(proc, nat)
        if tpl_text[0]:
            tpl_false = call_tok(tok, tpl_text[1], False)
            tpl_true = call_tok(tok, tpl_text[1], True)
        else:
            tpl_false = tpl_true = tpl_text
        try:
            vlm_text = (
                True,
                pu.apply_chat_template(proc, config, oai, num_images=ni, num_audios=na),
            )
            vlm_ids = call_tok(tok, vlm_text[1], False)
        except Exception as e:  # noqa: BLE001
            vlm_text = vlm_ids = (False, f"{type(e).__name__}: {str(e)[:60]}")
        ph = len(_MEDIA_TOKEN_RE.findall(eng_text[1]))
        print(
            f"  {name:14s} engine text vs template text: {classify_text(eng_text, tpl_text)}"
        )
        print(
            f"  {'':14s} ids: engine(True) vs template-ids(False): {classify(tok, eng_true, tpl_false)}"
        )
        print(
            f"  {'':14s}          engine(True) vs template-ids(True): {classify(tok, eng_true, tpl_true)}"
        )
        print(
            f"  {'':14s}          specials: engine(True)==engine(False): {'EQ' if eng_true == eng_false else classify(tok, eng_true, eng_false)}"
            f"   placeholders in engine render: {ph}"
        )
        print(
            f"  {'':14s} mlx-vlm text vs engine text: {classify_text(vlm_text, eng_text)}"
        )
        print(
            f"  {'':14s} mlx-vlm ids vs template-ids(False): {classify(tok, vlm_ids, tpl_false)}"
        )


def main():
    for label, path, takes_audio, trust in FAMILIES:
        run_family(label, path, takes_audio, trust)


if __name__ == "__main__":
    main()
