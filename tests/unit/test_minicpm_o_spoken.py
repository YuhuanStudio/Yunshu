"""What the speech head of MiniCPM-o 5.5 is given to say."""

from yunshu_engine.arch.minicpm_o.spoken import respell, simplified


class Bytes:
    """A tokenizer of UTF-8 bytes in which some words are one token, as in a real vocabulary."""

    def __init__(self, *words: str):
        self.words = {256 + i: w for i, w in enumerate(words)}

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            hit = next(
                (t for t, w in self.words.items() if text.startswith(w, i)), None
            )
            if hit is None:
                out += text[i].encode()
                i += 1
            else:
                out.append(hit)
                i += len(self.words[hit])
        return out

    def decode(self, ids):
        raw = b"".join(
            self.words[t].encode() if t in self.words else bytes([t]) for t in ids
        )
        return raw.decode(errors="replace")


def test_characters_change_one_for_one():
    text = "颱風來了，把門窗關好。Python 3.13 與 [x]"
    assert simplified(text) == "台风来了，把门窗关好。Python 3.13 与 [x]"
    assert len(simplified(text)) == len(text)


def test_a_respelled_word_takes_the_state_of_the_same_place():
    tok = Bytes("天空", "蓝色", "是")
    ids = tok.encode("天空是藍色")
    spoken, places = respell(tok, ids)
    assert tok.decode(spoken) == "天空是蓝色"
    # one token for the colour; it ends where the last byte of the written word ends
    assert len(spoken) == 3 and places == [0, 1, len(ids) - 1]


def test_a_character_split_into_bytes_never_runs_ahead():
    tok = Bytes("藍", "色")
    ids = tok.encode("藍色")
    spoken, places = respell(tok, ids)
    assert tok.decode(spoken) == "蓝色" and len(spoken) == 4
    assert places == [0, 0, 0, 1]


def test_words_without_a_traditional_form_are_untouched():
    tok = Bytes()
    ids = tok.encode("Cats purr. 天空")
    assert respell(tok, ids) == (ids, list(range(len(ids))))
