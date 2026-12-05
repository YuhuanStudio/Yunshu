"""yunshu-verify: command line of the verification system. Subcommands exist only once they do what they say.

The command bodies live in ``cli_info`` / ``cli_run`` / ``cli_refequiv`` / ``cli_ab`` (one per command group) and the parser in
``cli_parser``; this module re-exports every command, and ``cli_parser`` looks them up here at call time."""

from __future__ import annotations

import sys

from .cli_ab import (
    PROXY_CTX,
    _ab_dir,
    _impact_skip,
    _is_aa,
    _prefill_proxy_gate,
    _refactor_gate,
    _underpowered_cells,
    a_root,
    cmd_ab,
    cmd_ab_orphans,
    cmd_ab_reprioritize,
    cmd_ab_status,
    cmd_ab_wait,
    cmd_ab_worker,
    cmd_speed_pairs_worker,
    cmd_train,
    never_queued,
)
from .cli_info import (
    STATUS_ORDER,
    _evaluate,
    _table,
    cmd_compare,
    cmd_coverage,
    cmd_impact,
    cmd_m3sweep,
    cmd_manifest,
    cmd_migrate_status,
    cmd_optmatrix,
    cmd_preflight,
    cmd_probe,
    cmd_recalibrate_est,
    cmd_refactor_parity,
    cmd_reindex,
    cmd_runs,
    cmd_tiers,
)
from .cli_refequiv import (
    cmd_blocks,
    cmd_cold_ab,
    cmd_cold_ab_worker,
    cmd_contracts,
    cmd_hol_probe,
    cmd_refequiv,
    refequiv_label,
    refequiv_tag,
)
from .cli_run import (
    _done_cells,
    _finish,
    _items_provider,
    _lint_problems,
    cmd_gate,
    cmd_gpu,
    cmd_nightly,
    cmd_release,
    cmd_run,
    cmd_session,
)
from .quality import run as cmd_quality

__all__ = [
    "PROXY_CTX",
    "STATUS_ORDER",
    "_ab_dir",
    "_done_cells",
    "_evaluate",
    "_finish",
    "_impact_skip",
    "_is_aa",
    "_items_provider",
    "_lint_problems",
    "_prefill_proxy_gate",
    "_refactor_gate",
    "_table",
    "_underpowered_cells",
    "a_root",
    "cmd_quality",
    "cmd_ab",
    "cmd_ab_reprioritize",
    "cmd_ab_orphans",
    "cmd_ab_status",
    "cmd_ab_wait",
    "cmd_ab_worker",
    "cmd_cold_ab",
    "cmd_cold_ab_worker",
    "cmd_compare",
    "cmd_coverage",
    "cmd_gate",
    "cmd_gpu",
    "cmd_impact",
    "cmd_m3sweep",
    "cmd_manifest",
    "cmd_migrate_status",
    "cmd_nightly",
    "cmd_release",
    "cmd_optmatrix",
    "cmd_preflight",
    "cmd_probe",
    "cmd_recalibrate_est",
    "cmd_refactor_parity",
    "cmd_blocks",
    "cmd_contracts",
    "cmd_hol_probe",
    "cmd_refequiv",
    "cmd_reindex",
    "cmd_run",
    "cmd_runs",
    "cmd_session",
    "cmd_speed_pairs_worker",
    "cmd_tiers",
    "cmd_train",
    "never_queued",
    "refequiv_label",
    "refequiv_tag",
    "main",
]


def pin_modules() -> int:
    """Import every yunshu_verify module now (0.15 s, no MLX): a lazy ``from . import x`` hours into a run would otherwise load whatever a
    live checkout holds by then, and a planner that mixes two commits writes cells its own jobs cannot run (fixpath6 ``decode_ctx``)."""
    import importlib
    import pkgutil

    import yunshu_verify as pkg

    n = 0
    for m in pkgutil.walk_packages(pkg.__path__, "yunshu_verify."):
        if m.name.endswith(".__main__"):
            continue
        try:
            importlib.import_module(m.name)
            n += 1
        except Exception:  # noqa: BLE001  (an optional dependency missing here is that module's own error when it is used)
            pass
    return n


def main(argv: list[str] | None = None) -> int:
    pin_modules()
    from .cli_parser import main as _main

    return _main(argv)


if __name__ == "__main__":
    sys.exit(main())
