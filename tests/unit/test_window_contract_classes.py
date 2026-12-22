"""L-B-2 (PU-9): the batch classes implement one window contract (``blocks.speculative.WindowTransaction``) over different caches.

The shared part already lives in ``DecodeSet`` (admit / drop / join / leave) and in the protocol's four method signatures; what differs is
the cache each class commits and aborts. This pins both: identical signatures, one base class, and the per-class cache operation. A class that
converges (two classes with the same body) or drifts (a different signature) fails here."""

import ast
from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
CLASSES = {
    "DenseBatch": "round_driver/dense.py",
    "GenericBatch": "round_driver/generic.py",
    "FlashNextBatch": "arch/qwen4/flashnext.py",
    "DecodeBatch": "arch/qwen35/decode_batch.py",
}
# what a class gives the store in DecodeSet; ``_open_window`` only where a window is opened before the forward
SIGNATURES = {
    "_commit_window": ["self", "row", "handle", "path"],
    "_abort_window": ["self", "row", "handle"],
}
OPEN = ["self", "row", "n"]
# the classes still carrying their own begin / commit / abort (the list only shrinks)
OWN_STORE = ("FlashNextBatch",)
OWN_SIGNATURES = {
    "begin_window": OPEN,
    "commit_window": ["self", "row", "path"],
    "abort_window": ["self", "row"],
}


def _class(rel: str, name: str) -> ast.ClassDef:
    for n in ast.walk(ast.parse((PY / rel).read_text())):
        if isinstance(n, ast.ClassDef) and n.name == name:
            return n
    raise AssertionError(name)


def _methods(cls: ast.ClassDef) -> dict[str, ast.FunctionDef]:
    return {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}


def test_every_batch_class_has_the_protocol_signatures_and_the_one_base():
    for name, rel in CLASSES.items():
        cls = _class(rel, name)
        assert [ast.unparse(b) for b in cls.bases] == ["DecodeSet"], name
        ms = _methods(cls)
        wanted = OWN_SIGNATURES if name in OWN_STORE else SIGNATURES
        for m, args in wanted.items():
            assert [a.arg for a in ms[m].args.args] == args, f"{name}.{m}"
        if "_open_window" in ms:
            assert [a.arg for a in ms["_open_window"].args.args] == OPEN, name
        if name not in OWN_STORE:
            assert not set(ms) & {*OWN_SIGNATURES, "end_window"}, name


def test_the_cache_each_class_commits_is_what_differs():
    body = lambda name, m: ast.unparse(_methods(_class(CLASSES[name], name))[m])  # noqa: E731
    # dense rows: the slot buffers are appended optimistically; the window is length bookkeeping only (nothing to
    # open, abort puts the row's length back)
    assert "_open_window" not in _methods(_class(CLASSES["DenseBatch"], "DenseBatch"))
    assert "self._len" in body("DenseBatch", "_abort_window")
    assert "self._len" in body("DenseBatch", "_commit_window")
    # packed Qwen3.5 rows: the commit replays the accepted chain onto the GDN state / conv window (the tree commit's record)
    assert "tree_commit" in body("DecodeBatch", "_commit_window")
    # the generic layer: the row's own upstream cache, trimmed or committed through a speculative-cache transaction
    gen = body("GenericBatch", "_open_window") + body("GenericBatch", "_commit_window")
    assert "start_speculative_cache" in gen and "trim" in gen and "txn.commit" in gen
    # Flash-Next: the transaction of the chain forward's result for the row
    assert "_open_for" in body(
        "FlashNextBatch", "commit_window"
    ) and "transaction.commit" in body("FlashNextBatch", "commit_window")
    bodies = [
        body(n, "commit_window" if n in OWN_STORE else "_commit_window")
        for n in CLASSES
    ]
    assert len(set(bodies)) == len(bodies), (
        "two batch classes now share an identical commit_window body: merge them"
    )
