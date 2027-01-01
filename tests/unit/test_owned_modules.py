"""Owned modules (blocks/owned.py): an in-place class swap that keeps the module's name, identity and registries intact.

Post-release row 1 (a block owning the Qwen3.5 / Flash-Next prefill forward) swaps the class of attention / GDN modules in
place instead of wrapping them. The census guard fails when a strict ``type(x) is <model class>`` gate appears that would
not see an owned subclass.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten  # noqa: E402

from yunshu_engine.blocks import kv, owned  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


class Attention(nn.Module):
    """Stands for a model attention class (a name matcher keys on ``Attention`` + its module)."""

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.scale = 0.5

    def __call__(self, x):
        return self.q_proj(x)


class Mixin:
    def __call__(self, x):
        return super().__call__(x) * 2


def test_an_owned_module_keeps_its_name_identity_and_parameters():
    m = Attention()
    before = dict(tree_flatten(m.parameters()))
    q = m.q_proj
    ident = id(m)
    assert owned.own(m, Mixin) is True
    cls = type(m)
    assert id(m) == ident and m.q_proj is q  # the instance, not a wrapper
    assert cls.__name__ == "Attention" and cls.__module__ == Attention.__module__
    assert isinstance(m, Attention) and isinstance(m, Mixin)
    assert owned.is_owned(m) and owned.base_class(cls) is Attention
    after = dict(tree_flatten(m.parameters()))
    assert before.keys() == after.keys()
    x = mx.ones((1, 4))
    # the mixin owns the call, super() is the model's
    assert mx.array_equal(m(x), Attention.__call__(m, x) * 2).item()
    assert m.scale == 0.5  # plain attributes are the instance's own


def test_owning_is_idempotent_and_disown_restores_the_model_class():
    m = Attention()
    assert owned.own(m, Mixin) is True
    first = type(m)
    assert owned.own(m, Mixin) is False and type(m) is first  # never wrapped twice
    # one cached class per (base, mixin)
    assert owned.owned_class(Attention, Mixin) is first
    assert owned.disown(m) is True
    assert type(m) is Attention and not owned.is_owned(m)
    assert owned.disown(m) is False


class OtherMixin:
    def __call__(self, x):
        return super().__call__(x) + 1


def test_owning_a_module_another_mixin_owns_raises_instead_of_dropping_it():
    m = Attention()
    owned.own(m, Mixin)
    with pytest.raises(ValueError, match="already owned"):
        owned.own(m, OtherMixin)
    assert isinstance(m, Mixin)  # untouched
    owned.disown(m)
    assert owned.own(m, OtherMixin) is True


def test_the_class_registry_sees_the_model_class_once(monkeypatch):
    a, b = Attention(), Attention()
    owned.own(a, Mixin)
    monkeypatch.setattr(kv, "_attention_modules", lambda lm: [a, b])
    assert kv._attention_classes(object()) == [Attention]


# every strict `type(x) is <model class>` gate must go through owned.base_class: an owned subclass is not that class
MODEL_CLASS = re.compile(
    r"type\([^()]*\)\s+is\s+(?:not\s+)?"
    r"(?:\w+\.)*(Qwen\w*(?:Attention|GatedDeltaNet|MLP|DecoderLayer|SparseMoeBlock)|GatedDeltaNet)\b"
)


def test_no_strict_type_gate_on_a_model_class_remains():
    offenders = []
    for path in ROOT.rglob("*.py"):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if MODEL_CLASS.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not offenders, (
        "a strict type() gate on a model class does not see an owned subclass; use blocks.owned.base_class(type(x)):\n"
        + "\n".join(offenders)
    )


def test_the_gdn_prework_gate_asks_for_the_base_class():
    # the Qwen3.5 (oMLX) tree is the only one with a decode gate on the model's own class; the Flash-Next tree selects by flavor
    text = (ROOT / "kernels/omlx/gdn_prework.py").read_text()
    assert re.search(
        r"base_class\(\s*type\(module\)\s*\)\s*is not Qwen3_5GatedDeltaNet", text
    )


def _reader(scale):
    """A module class whose method reads a global, as upstream's attention reads ``mx``."""
    space = {"scale": scale, "__name__": "upstream"}
    exec("def __call__(self, x):\n    return scale * x\n", space)
    return type("Attention", (), {"__call__": space["__call__"]})


def test_what_belongs_to_no_model_is_bound_once_for_a_class():
    """A class for every module of every layer cost Gemma 4 E2B 7 % of its decode speed (B-170's follow-up)."""
    cls = _reader(2)
    a, b, c = cls(), cls(), cls()
    for module in (a, b, c):
        owned.bind_globals(module, {"scale": 3}, shared=True)
    assert type(a) is type(b) is type(c) is not cls
    assert owned.base_class(type(a)) is cls and a(5) == 15
    assert cls()(5) == 10  # upstream's own is untouched


def test_a_model_s_own_binding_leaves_the_shared_class_alone():
    cls = _reader(2)
    a, b = cls(), cls()
    for module in (a, b):
        owned.bind_globals(module, {"scale": 3}, shared=True)
    shared = type(b)
    owned.bind_globals(a, {"scale": 7})
    assert a(5) == 35 and b(5) == 15 and type(b) is shared
    owned.instance_class(b).extra = True
    assert type(b) is not shared and not hasattr(shared, "extra") and b(5) == 15
    assert owned.base_class(type(a)) is owned.base_class(type(b)) is cls
    c = cls()
    owned.bind_globals(c, {"scale": 3}, shared=True)
    assert type(c) is shared


def test_binding_again_and_again_adds_no_classes():
    """A module bound for its class and for itself, as at every reinstallation: the depth of its classes stays."""
    cls = _reader(2)
    a = cls()
    for scale in range(3, 12):
        owned.bind_globals(a, {"scale": scale}, shared=True)
        owned.instance_class(a).extra = scale
        assert a(5) == 5 * scale and a.extra == scale
    assert len(type(a).__mro__) <= 4
