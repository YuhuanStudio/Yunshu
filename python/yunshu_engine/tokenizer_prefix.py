"""Exact prefix reuse at a non-normalized Qwen added-token fence.

BPE and NFC process separate segments around non-normalized added tokens. Keep
only prefixes ending at <|im_end|>, never an arbitrary text/token boundary.
Unknown tokenizers, processors, special-token policies and encoder overrides
fall back to full encoding. Entries are bounded by text and token storage.
"""

import array
import itertools
import json
import sys
from collections import OrderedDict
from threading import RLock

from .request_tracker import may_keep


def _adds_no_tokens(processor, processors) -> bool:
    """A TemplateProcessing whose single-sequence template is the bare sequence (no BOS/EOS, no special tokens): what the stock fast
    tokenizer carries when the checkpoint declares no bos/eos handling. It leaves a segment's ids exactly as the model made them."""
    if type(processor) is not processors.TemplateProcessing:
        return False
    try:
        state = json.loads(processor.__getstate__())
    except (TypeError, ValueError):
        return False
    return state.get("single") == [
        {"Sequence": {"id": "A", "type_id": 0}}
    ] and not state.get("special_tokens")


class TokenizerPrefixCache:
    def __init__(self, max_bytes=48 << 20, max_entries=16):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.bytes = 0
        self.identity = None
        self._epoch = 0
        self._lock = RLock()
        self.hits = 0
        self.reused_tokens = 0

    def clear(self):
        with self._lock:
            self.entries.clear()
            self.bytes = 0
            self.identity = None
            self._epoch += 1

    def qualify(self, tokenizer):
        from mlx_lm.tokenizer_utils import TokenizerWrapper
        from tokenizers import normalizers, processors

        from yunshu_engine.arch import registry

        raw = (
            tokenizer._tokenizer
            if isinstance(tokenizer, TokenizerWrapper)
            else tokenizer
        )
        if (
            type(raw) not in registry.tokenizer_fence_classes()
            or "encode" in vars(raw)
            or raw.split_special_tokens
            or raw.bos_token is not None
        ):
            return None
        backend = raw.backend_tokenizer
        if backend.truncation or backend.padding:
            return None
        if (
            backend.normalizer is not None
            and type(backend.normalizer) is not normalizers.NFC
        ):
            return None
        processor = backend.post_processor
        if (
            processor is not None
            and type(processor) is not processors.ByteLevel
            and not _adds_no_tokens(processor, processors)
        ):
            return None
        fence = "<|im_end|>"
        fence_id = raw.convert_tokens_to_ids(fence)
        added = backend.get_added_tokens_decoder()
        if any(fence in str(value) and str(value) != fence for value in added.values()):
            return None
        token = added.get(fence_id)
        if (
            token is None
            or str(token) != fence
            or token.normalized
            or token.lstrip
            or token.rstrip
            or token.single_word
            or not token.special
        ):
            return None

        def state(obj):
            return obj.__getstate__() if obj is not None else None

        # Invalidate if the loaded tokenizer's configuration changes in place.
        identity = (
            raw,
            backend,
            backend.get_vocab_size(),
            state(backend.normalizer),
            state(backend.pre_tokenizer),
            state(processor),
            tuple((key, value.__getstate__()) for key, value in sorted(added.items())),
        )
        return identity, fence, fence_id

    def encode(self, tokenizer, text, *, add_special_tokens=True):
        qualification = self.qualify(tokenizer)
        if qualification is None:
            self.clear()
            return self._full_encode(tokenizer, text, add_special_tokens)
        with self._lock:
            return self._encode_qualified(
                tokenizer, text, add_special_tokens, qualification
            )

    @staticmethod
    def _full_encode(tokenizer, text, add_special_tokens):
        try:
            return tokenizer.encode(text, add_special_tokens=add_special_tokens)
        except TypeError:
            return tokenizer.encode(text)

    def _encode_qualified(self, tokenizer, text, add_special_tokens, qualification):
        def full(text):
            return self._full_encode(tokenizer, text, add_special_tokens)

        identity, fence, fence_id = qualification
        identity += (add_special_tokens,)
        if self.identity != identity:
            self.clear()
            self.identity = identity
        epoch = self._epoch
        match = max(
            (prefix for prefix in self.entries if text.startswith(prefix)),
            key=len,
            default=None,
        )
        if match is None:
            ids = full(text)
        else:
            prefix_ids = self.entries[match][0]
            ids = list(prefix_ids) + full(text[len(match) :])
        if self._epoch != epoch:
            return ids
        if match is not None:
            self.entries.move_to_end(match)
            self.hits += 1
            self.reused_tokens += len(prefix_ids)
        self._remember(text, ids, fence, fence_id, None)
        return ids

    def _remember(self, text, ids, fence, fence_id, reach):
        """Keep the prefix ending at the text's last fence (ids, and the char reach of each token when known)."""
        end = text.rfind(fence)
        if end < 0 or not may_keep():
            return
        end += len(fence)
        # With normalized=False, no occurrence can merge into ordinary BPE.
        # Match the final literal occurrence to its added-token position.
        count = text[:end].count(fence)
        positions = [i for i, value in enumerate(ids) if value == fence_id]
        if len(positions) != count:
            return
        prefix = text[:end]
        n = positions[-1] + 1
        prefix_ids = array.array("i", ids[:n])
        prefix_reach = None if reach is None else array.array("i", reach[:n])
        # 4 bytes a token for the ids and again for the reach, plus the text
        size = sys.getsizeof(prefix) + 4 * n * (1 if prefix_reach is None else 2)
        if size > self.max_bytes or self.max_entries <= 0:
            return
        old = self.entries.pop(prefix, None)
        if old:
            self.bytes -= old[1]
            if prefix_reach is None and old[2] is not None:
                prefix_reach = old[2]
                size = sys.getsizeof(prefix) + 8 * n
        self.entries[prefix] = (prefix_ids, size, prefix_reach)
        self.bytes += size
        while self.bytes > self.max_bytes or len(self.entries) > self.max_entries:
            _, (_, removed, _) = self.entries.popitem(last=False)
            self.bytes -= removed

    def reach(self, tokenizer, text, ids):
        """For each token of ``ids`` (the encoding of ``text``), the running maximum of its character end offsets in ``text``.

        ``prompt_caching.token_boundaries`` turns a character endpoint into a token count with one bisect over it. Computing it
        encodes the whole text again for the offsets (160-230 ms at 170K tokens); the tokens before the last remembered fence are
        independent of what follows, so only the text after the longest remembered prefix that has its reach is encoded. None when
        the tokenizer is not certified or its ids differ from ``ids`` (the caller then runs the full computation)."""
        qualification = self.qualify(tokenizer)
        if qualification is None:
            return None
        raw = getattr(tokenizer, "_tokenizer", tokenizer)
        if not callable(raw):
            return None
        identity, fence, fence_id = qualification
        with self._lock:
            if self.identity != identity + (False,) and self.identity != identity + (
                True,
            ):
                return None
            match = max(
                (
                    prefix
                    for prefix, entry in self.entries.items()
                    if entry[2] is not None and text.startswith(prefix)
                ),
                key=len,
                default=None,
            )
            if match is None:
                prefix_ids, prefix_reach, start = (), (), 0
            else:
                prefix_ids, _, prefix_reach = self.entries[match]
                start = len(match)
            try:
                enc = raw(
                    text[start:], add_special_tokens=False, return_offsets_mapping=True
                )
            except (TypeError, ValueError, NotImplementedError, KeyError):
                return None
            plain = list(enc["input_ids"])
            if (
                len(ids) != len(prefix_ids) + len(plain)
                or list(ids) != list(prefix_ids) + plain
            ):
                return None
            tail = itertools.accumulate(
                (max(a, b) + start for a, b in enc["offset_mapping"]),
                max,
                initial=prefix_reach[-1] if prefix_reach else 0,
            )
            reach = array.array("i", prefix_reach)
            reach.extend(itertools.islice(tail, 1, None))
            self._remember(text, ids, fence, fence_id, reach)
            return reach
