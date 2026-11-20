import contextlib
import types

import mlx.core as mx

from yunshu_engine import prefill_commit


def test_noop_without_config(monkeypatch):
    monkeypatch.delattr(mx, "config", raising=False)
    with prefill_commit.span_commit_cap():
        pass


def test_scoped_stock_cap(monkeypatch):
    seen = {}

    @contextlib.contextmanager
    def scoped(**kw):
        seen.update(kw)
        yield

    monkeypatch.setattr(
        mx, "config", types.SimpleNamespace(scoped_update=scoped), raising=False
    )
    with prefill_commit.span_commit_cap():
        pass
    assert seen == {"MLX_MAX_MB_PER_BUFFER": 50}
