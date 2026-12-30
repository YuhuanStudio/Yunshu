"""The voice of MiniCPM-o 5.5 goes on from what it said: tiny random weights, on the CPU."""

import mlx.core as mx

from yunshu_engine.arch.minicpm_o.speech import SpeechHead, sound_budget

RAW = dict(
    condition_type="tokens_and_hidden_merge",
    normalize_projected_hidden_type="l2_norm",
    hidden_size=16,
    intermediate_size=32,
    num_attention_heads=2,
    num_key_value_heads=2,
    num_hidden_layers=2,
    max_position_embeddings=256,
    llm_dim=8,
    llm_hidden_size=8,
    num_audio_tokens=12,
    num_text_tokens=40,
    num_vq=1,
    audio_bos_token_id=30,
    text_eos_token_id=31,
    num_spk_embs=0,
)


def test_a_piece_hears_the_piece_before_it_and_the_budget_ends_a_runaway():
    head = SpeechHead(RAW)
    head.eval()
    state = head.reply()
    words, hidden = mx.array([1, 2, 3]), mx.ones((3, 8))
    first = head.condition(words, hidden, last=False)
    closing = head.condition(words, hidden, last=True)
    assert closing.shape[1] == first.shape[1] + 1 == 5
    said = list(head.tokens(first, limit=6, state=state))
    held = state.cache[0].offset
    assert state.said == said and held >= first.shape[1]
    list(head.tokens(closing, limit=6, state=state))
    assert state.cache[0].offset > held + 4  # went on, did not begin again
    assert head.condition(mx.array([]), None, last=True).shape[1] == 2
    assert head.room(head.reply(), 3) and not head.room(state, 10)


def test_the_bound_is_the_releases():
    assert [sound_budget(n) for n in (0, 2, 10, 40)] == [75, 75, 300, 500]
