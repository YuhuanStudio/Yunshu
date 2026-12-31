"""Length labels are served lengths (scripts/research/prompt_len.py); tokenizer-only, no model weights."""

import re
from types import SimpleNamespace

import pytest
from scripts.research import conc_probe
from scripts.research import prompt_len as pl

from tests.support.harness_path import harness_path
from tests.support.host_paths import unreadable_reason
from tests.support.model_paths import model_dir

SMALL = model_dir("Qwen3.5-0.8B-MLX-bf16")
_SMALL_REASON = unreadable_reason(SMALL)
needs_tok = pytest.mark.skipif(
    _SMALL_REASON is not None,
    reason=f"small tokenizer not readable here: {_SMALL_REASON}",
)
RESEARCH = harness_path()


@pytest.fixture(scope="module")
def tok():
    return pl.load_tokenizer(SMALL)


def test_check_served_length_tolerance_and_turns():
    assert pl.default_tol(1024) == 16 and pl.default_tol(131072) == 1311
    assert pl.check_served_length(1024, {"prompt_tokens": 1034}) == 1034
    with pytest.raises(pl.PromptLengthMismatchError):
        pl.check_served_length(1024, {"prompt_tokens": 1100})
    with pytest.raises(pl.PromptLengthMismatchError):
        pl.check_served_length(
            2048, {"prompt_tokens": 28}
        )  # a "2K" bench that ran 28 tokens
    assert pl.check_served_length(1024, {"prompt_tokens": 5000}, turn=2) is None
    for bad in (None, {}, {"prompt_tokens": None}, {"prompt_tokens": True}):
        with pytest.raises(pl.PromptLengthMismatchError):
            pl.check_served_length(1024, bad)
    with pytest.raises(pl.PromptLengthMismatchError):
        pl.check_served_length(1024, {"prompt_tokens": 1030}, tol=2)


@needs_tok
@pytest.mark.parametrize("target", [64, 300, 1024, 4096])
def test_build_text_hits_served_length_exactly(tok, target):
    src = "Alpha beta gamma delta. " * 10
    text = pl.build_text(tok, src, target, suffix="\nSummarise.")
    assert pl.served_tokens(tok, text) == target
    assert text.endswith("\nSummarise.")


@needs_tok
def test_build_text_accounts_for_media_and_system(tok):
    text = pl.build_text(tok, "word " * 50, 500, media_tokens=70, system="Be brief.")
    assert pl.served_tokens(tok, text, 70, "Be brief.") == 500
    assert pl.served_tokens(tok, text, 0, "Be brief.") == 430
    with pytest.raises(ValueError):
        pl.build_text(tok, "word", 5)


@needs_tok
def test_chars_alias_converts_to_tokens(tok):
    n = pl.tokens_from_chars(tok, 16000)
    assert 2500 < n < 5500  # ~4K tokens, the thing the characters were read as


@needs_tok
def test_conc_probe_body_is_labelled_length(tok, monkeypatch):
    monkeypatch.setattr(conc_probe, "filler", lambda n, salt: pl.filler_source(n))
    b = conc_probe.body("m", 3, 16, None, True, ctx_tokens=700, tok=tok)
    assert pl.served_tokens(tok, b["messages"][0]["content"]) == 700


@needs_tok
def test_conc_probe_ctx_chars_is_a_logged_alias(tok, capsys):
    a = SimpleNamespace(ctx_tokens=None, ctx_chars=16000)
    n = conc_probe.ctx_tokens_from_args(a, tok)
    assert n == pl.tokens_from_chars(tok, 16000)
    assert "deprecated" in capsys.readouterr().out
    assert (
        conc_probe.ctx_tokens_from_args(
            SimpleNamespace(ctx_tokens=None, ctx_chars=None), tok
        )
        == 4096
    )
    with pytest.raises(SystemExit):
        conc_probe.ctx_tokens_from_args(SimpleNamespace(ctx_tokens=8, ctx_chars=8), tok)


def test_conc_probe_run_one_label_check_needs_usage():
    # run_one raises on a mismatched served length before recording the row
    assert pl.check_served_length(4096, {"prompt_tokens": 4100}) == 4100


# --- guard: a script that sends chat prompts AND takes a length argument must use prompt_len ---------------------
SENDS = re.compile(r"chat/completions|generate_stream|/v1/messages")
LENGTH_ARG = re.compile(
    r"""["']--[a-z0-9-]*(?:ctx|size|words|chars|pp|prompt-?len|prompt-?tokens|context|lengths?)[a-z0-9-]*["']"""
)
ALLOW = {
    "standing_turns_probe.py": "--context sizes the filler of the conversation in words; the server's turn stages print the served prompt tokens, both arms send the same text",
    "b630_yield_probe.py": "--context sizes the filler of the background conversation; every turn records the served prompt tokens, all arms run the same text",
    "reasoning_reuse.py": "max_tokens bounds are reply limits; the script compares cached tokens of the served prompts",
    "sdk_check.py": "sizes are picture sizes; max_tokens bounds are small fixed replies, no prompt length is labelled",
    "image_count.py": "SIZES are picture sizes in pixels; the script compares count_tokens with the served prompt tokens",
    "compaction_tool_calls.py": "--words sizes the filler of one chapter; the check asserts tool calls, compactions and answers, no result is labelled with a length",
    "tool_silence.py": "--tokens bounds the reply of a file-writing call; no result is labelled with a prompt length",
    "inkling2_engine_compare.py": "--ctx-size is a competitor server flag (context window), not a prompt length; the three prompts are fixed texts and the decode rate uses the served usage completion tokens",
    # --ctx-size / --paged-ssd-cache-max-size / --hot-cache-max-size are competitor server flags (context window, cache sizes)
    "gencmp.py": "competitor server flags (--ctx-size, cache max sizes), not prompt lengths; served prompt_tokens are recorded per row",
    # --sizes is the word count of a filler prompt; the two arms are compared token by token on identical rendered prompts
    "inkling2_engine_vs_stock.py": "--sizes is a filler word count; both arms run the same rendered prompt and are compared token by token",
    # --words sizes a filler prompt for a memory-peak ladder; each stage records the served usage.prompt_tokens next to
    # the peak, and no result is labelled with a token length
    "mlxmain_load_peak.py": "--words sizes the filler of a memory-peak ladder; each stage records served prompt_tokens, no length-labelled result",
    # the flag name contains "prefill-step-size": an engine prefill chunk size, not a prompt length
    "bench_reference_runtime.py": "--prefill-step-size is the engine's prefill chunk size, not a prompt length",
    # --context-file is a path to a prompt file; the served length is checked by validate_long_usage (>= 32768)
    "docs016_console.py": "--context-file is a path to a prompt file, not a length; served prompt_tokens are checked by validate_long_usage",
    # --text-lengths is a variant count; the prompts are fixed sentence-count sweeps compared token-by-token between arms
    "media_identity.py": "--text-lengths is a variant count per sweep step; the prompts are fixed sentence-count sweeps (65..~2000 tokens) compared between arms, not length-labelled cells",
    # profiling scripts (dispatch census, host profile): the prompt is a repeated filler cut to --ctx tokens by the tokenizer,
    # the run reads engine internals per round; no served-length cell or speed claim depends on prompt_tokens
    "fn_dispatch_census.py": "profiling probe: filler prompt cut to --ctx tokens, no length-labelled result",
    "fn_host_profile.py": "profiling probe: filler prompt cut to --ctx tokens, no length-labelled result",
    "fn_prelude_profile.py": "profiling probe: filler prompt cut to --ctx tokens, no length-labelled result",
    "host_step_profile.py": "profiling probe: filler prompt cut to --ctx tokens, no length-labelled result",
    # the matched string is the footprint CLI's --swapped flag (a process option), not a length argument
    "swap_probe.py": "the matched string is the footprint CLI's --swapped flag (a process option), not a prompt length",
    # --user-words sizes the filler of each follow-up turn; no length is labelled. The results are the usage fields per turn
    # (prompt_tokens, cached_tokens) and their differences (recomputed, extra), so no served length is claimed
    "multiturn_hit_cost.py": "--user-words sizes the filler of each turn; the results are the response usage per turn (prompt, cached) and their differences, no length label",
    # the matched strings are limits of the judge (sessions, errors, GiB, first-audio ms), not prompt lengths
    "fish_soak.py": "voice soak: spoken turns of fixed recordings; its length-like options are the judge's limits",
    # --words sizes one fixed filler prompt repeated for warm-cache TTFT; rows record the served prompt_tokens and the
    # run asserts cached_tokens, so no length label is claimed
    "bigmoe_serve_probe.py": "the 1K..32K rungs are character-sized targets (about 3.6 characters per token); every row records the served prompt_tokens next to its rung, and the report quotes those, not the rung label",
    # --ctx targets are fitted with yunshu_verify.tokensize.fit against the served tokenizer (/tokenize count) and every
    # row records the served usage.prompt_tokens, so the length label is the measured one
    "host_split_plain.py": "--ctx sizes the filler with the engine tokenizer (worker.prompt_of); the probe times decode steps and labels no served length",
    "fn_copy_ab.py": "--ctx targets are fitted to the served tokenizer count by tokensize.fit and each row records the served prompt_tokens",
    "warm_repeat_probe.py": "--words sizes a fixed filler prompt repeated for warm-cache TTFT; no length label is claimed, the rows record the served prompt_tokens and cached_tokens are asserted",
}


def _flagged():
    out = {}
    for p in sorted(RESEARCH.glob("*.py")):
        text = p.read_text()
        if SENDS.search(text) and LENGTH_ARG.search(text):
            out[p.name] = "prompt_len" in text
    return out


def test_length_argument_scripts_use_the_helper_or_are_allowlisted():
    flagged = _flagged()
    missing = sorted(n for n, uses in flagged.items() if not uses and n not in ALLOW)
    assert not missing, (
        f"{missing}: import prompt_len and check_served_length, or allowlist with a reason"
    )
    stale = sorted(n for n in ALLOW if n not in flagged or flagged[n])
    assert not stale, f"{stale}: allowlisted but no longer needs it (remove the entry)"


MIGRATED = (
    "tfbench.py",
    "conc_probe.py",
    "phaseb_conc.py",
    "multimodal_apc.py",
    "anenative_conc.py",
    "apc_peak_timeline.py",
    "apc_restart_probe.py",
    "apc_restore_identity.py",
    "bench_context_batch.py",
    "bench_mixed_load.py",
    "bqsa_identity.py",
    "convfuse_identity.py",
    "flashnext80_engines.py",
    "flashnext80_footprint.py",
    "lone_decode_bench.py",
    "memadmit_refuse.py",
    "memory_ab.py",
    "phase_probe.py",
    "probe_server_path.py",
    "roundgap_run.py",
    "sampledspec_conc.py",
    "sampledspec_promotion.py",
    "servedev_resident.py",
    "tf110_probe.py",
)


# Harnesses whose one request gets no usage back, so check_served_length has nothing to check. They build the
# length with prompt_len (build_text via conc_probe.body) and say so in their output: tokenizer-served, not
# server-verified. Keep this list to the refusal path only; a successful response must be checked.
TOKENIZER_SERVED = {
    "memadmit_refuse.py": "the 507 refusal carries no usage; the length is the tokenizer's served_tokens, recorded as such",
}


def test_migrated_harnesses_use_the_check():
    for name in MIGRATED:
        text = (RESEARCH / name).read_text()
        if name in TOKENIZER_SERVED:
            assert "import prompt_len" in text and "served_tokens(" in text, name
            assert "check_served_length" not in text, (
                f"{name}: now checks the length, drop the exemption"
            )
        else:
            assert "check_served_length" in text, name


class _WordTok:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)

    def apply_chat_template(self, msgs, tokenize=True, **kw):
        return ["<tpl>"] + [w for m in msgs for w in m["content"].split()]


def test_empty_source_and_missing_corpus_raise_instead_of_spinning(
    monkeypatch, tmp_path
):
    """2026-11-11: in the ci-local sandbox the P5Plus corpus read as empty and build_text looped forever."""
    with pytest.raises(ValueError, match="empty source"):
        pl.build_text(_WordTok(), "", 64)
    monkeypatch.setattr(conc_probe, "CORPUS", tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        conc_probe.filler(100, 0)


class _TemplateTok(_WordTok):
    """A word tokenizer whose chat template adds a fixed overhead (Gemma's rendered prompt added 129 tokens)."""

    def __init__(self, overhead):
        self.overhead = overhead

    def apply_chat_template(self, msgs, tokenize=True, **kw):
        return ["<tpl>"] * self.overhead + [
            w for m in msgs for w in m["content"].split()
        ]


ASK = "\n\n---\nWrite a long essay. Keep writing at length."  # 9 words on _WordTok


def test_fit_text_calibrates_to_a_large_template_overhead():
    """2026-11-11 nax-gemma2 speed cell: a Qwen-sized prompt file served 1153 tokens for a 1024 label."""
    tok = _TemplateTok(129)
    body = " ".join(f"w{i}" for i in range(1500))
    assert (
        pl.served_tokens(tok, body + ASK) == 1500 + 9 + 129
    )  # the unfixed file: label missed by 129
    text = pl.fit_text(tok, body, 1024, suffix=ASK)
    assert pl.served_tokens(tok, text) == 1024
    assert text.endswith(ASK)


def test_fit_text_takes_a_length_inside_tol_when_the_exact_one_is_unreachable(
    monkeypatch,
):
    """2026-11-12 textdriver-id3b-b: Qwen2.5's BPE made 8192 exactly unreachable; the cell refused."""
    tok = _TemplateTok(129)
    body = " ".join(f"w{i}" for i in range(1500))
    real = pl.build_text

    def exact_unreachable(tok, source, target, **kw):
        if target == 1024:
            raise ValueError("cannot construct served length 1024")
        return real(tok, source, target, **kw)

    monkeypatch.setattr(pl, "build_text", exact_unreachable)
    text = pl.fit_text(tok, body, 1024, suffix=ASK)
    assert abs(pl.served_tokens(tok, text) - 1024) <= pl.default_tol(1024)
    assert text.endswith(ASK)


def test_fit_text_keeps_text_within_tolerance_unchanged():
    tok = _TemplateTok(0)
    body = " ".join(f"w{i}" for i in range(1015))  # 1015 + 9 ask words = 1024 served
    assert pl.fit_text(tok, body, 1024, suffix=ASK) == body + ASK


def test_decode_prompt_is_calibrated_to_the_served_template(tmp_path, monkeypatch):
    from scripts.research import tfbench

    monkeypatch.setattr(tfbench, "PROMPT_VARIANT_DIR", tmp_path)
    monkeypatch.delenv("TFB_EXACT_PROMPTS", raising=False)
    body = " ".join(f"w{i}" for i in range(1500))
    monkeypatch.setattr(
        tfbench, "load_variant_prompt", lambda name, variant=0: body + ASK
    )
    tok = _TemplateTok(129)
    assert pl.served_tokens(tok, body + ASK) != 1024  # what the old decode path sent
    text = tfbench.decode_prompt("prose", 1024, False, 0, tok=tok)
    assert pl.served_tokens(tok, text) == 1024
    assert text.endswith(ASK)
    assert (
        tfbench.decode_prompt("prose", 1024, False, 0) == body + ASK
    )  # no tokenizer: file as before


def test_phaseb_conc_request_survives_an_unreachable_exact_length(monkeypatch):
    """2026-11-22 r13-conc-glm5/dsv4: some (context, salt) pairs have no exact served length (BPE join); the cell died."""
    from scripts.research import phaseb_conc

    tok = _TemplateTok(129)
    real = pl.build_text

    def exact_unreachable(tok, source, target, **kw):
        if target == 256:
            raise ValueError("cannot construct served length 256")
        return real(tok, source, target, **kw)

    monkeypatch.setattr(pl, "build_text", exact_unreachable)
    monkeypatch.setattr(
        conc_probe, "filler", lambda n, salt: " ".join(f"w{salt}x{i}" for i in range(n))
    )
    text = phaseb_conc.request_text(tok, 256, 102)
    assert abs(pl.served_tokens(tok, text) - 256) <= pl.default_tol(256)


class _SkipTok:
    """'X' encodes to two tokens, so a cut inside one jumps the length by 2 and a plain budget walk skips a target."""

    chat_template = "x"

    def encode(self, text, add_special_tokens=False):
        out = []
        for ch in text:
            out += [ord(ch), -1] if ch == "X" else [ord(ch)]
        return out

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i >= 0)

    def apply_chat_template(
        self, msgs, tokenize=True, add_generation_prompt=True, **kw
    ):
        return self.encode("".join(m["content"] for m in msgs))


@pytest.mark.parametrize("target", range(200, 212))
def test_build_text_hits_a_length_a_cut_skips(target):
    tk = _SkipTok()
    text = pl.build_text(tk, "aXbXcXdX", target, suffix="!")
    assert pl.served_tokens(tk, text) == target
