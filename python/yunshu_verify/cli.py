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
    cmd_ab_reprioritize,
    cmd_ab_orphans,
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
    cmd_cold_ab,
    cmd_cold_ab_worker,
    cmd_blocks,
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


def main(argv: list[str] | None = None) -> int:
    from .cli_parser import main as _main

    return _main(argv)


if __name__ == "__main__":
    sys.exit(main())
