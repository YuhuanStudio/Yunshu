"""Diagnostic launcher: `yunshu serve` with one row-lockstep piece switched off (isolating a solo != burst difference).

P3_VARIANT=nolock    run_rows runs the row callables one after the other (no shared projections, no shared gather)
P3_VARIANT=nosplit  the generic split prefill is not installed (R-1.3c alone)
P3_VARIANT=noswitch  routed-expert gathers are never shared (dense projections still are)
Anything else is an error (fails closed). Arguments are yunshu_cli's."""

from __future__ import annotations

import os
import sys


def apply(variant: str, rl) -> None:
    if (
        variant != "nosplit"
    ):  # every other variant measures the split prefill, which is off by default
        from yunshu_engine.arch.generic import hooks as _hooks

        _hooks.ENGAGE_ROUTED_SPLIT = True
    if variant == "nolock":
        rl.run_rows = lambda fns: [fn() for fn in fns]
    elif variant == "noswitch":
        rl.intercept_switch = lambda module, x, indices, sorted_indices: None
    elif variant == "cand":  # nothing switched off
        pass
    elif variant == "nosplit":
        from yunshu_engine.arch.generic import hooks

        hooks.split_capable = lambda cfg, **kw: False
    else:
        raise SystemExit(f"unknown P3_VARIANT {variant!r}")


def main() -> None:
    from yunshu_engine.kernels import row_lockstep

    apply(os.environ["P3_VARIANT"], row_lockstep)
    from yunshu_cli import main as cli_main

    sys.argv = ["yunshu", *sys.argv[1:]]
    cli_main()


if __name__ == "__main__":
    main()
