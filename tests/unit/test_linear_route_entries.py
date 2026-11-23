"""``blocks.linear.window_route``: the decode-window row-exact entries (``head_linear`` / ``window_rows``) as a route.

``_old_live`` is ``kernels.window_rows._live`` plus the head-vs-projection split of its ``install`` patches
(``qhead_as_linear`` vs ``qlinear_call``), frozen as the oracle.
"""

from __future__ import annotations

import itertools

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.blocks import linear as linear_mod  # noqa: E402
from yunshu_engine.kernels import window_rows  # noqa: E402


def _old(m, depth, marked, head):
    if depth and marked and 1 < m <= window_rows.MAX_ROWS:
        return "head_rows" if head else "window_rows"
    return None


def test_window_route_equals_the_install_patch_predicate():
    seen = set()
    for m, depth, marked, head in itertools.product(
        (0, 1, 2, 7, 8, 9, 128, 4096), (0, 1, 2), (True, False), (True, False)
    ):
        got = linear_mod.window_route(m, depth=depth, marked=marked, head=head)
        want = _old(m, depth, marked, head)
        assert (got.value if got else None) == want, (m, depth, marked, head)
        seen.add(got)
    assert seen == {None, *linear_mod.WindowRoute}


def test_window_route_bound_is_the_kernels_bound():
    assert linear_mod.window_route(
        window_rows.MAX_ROWS, depth=1, marked=True, head=False
    )
    assert (
        linear_mod.window_route(
            window_rows.MAX_ROWS + 1, depth=1, marked=True, head=False
        )
        is None
    )
