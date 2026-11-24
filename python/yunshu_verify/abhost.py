"""What the ``abrun.Runner`` stage mixins (``abstages*``) expect their host to provide: declarations for the type checker only
(nothing here exists at run time; the Runner defines every one of them)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .abrun import Arm


class StageHost:
    if TYPE_CHECKING:
        a: Any
        gq: Any
        log: Any
        stages: list[str]
        rounds_state: dict[int, dict]
        state: dict
        dir: Path
        base: Arm
        cand: Arm
        entry: dict
        env: dict[str, str]
        base_env: dict[str, str]
        cand_env: dict[str, str]
        model_dir: Path
        run_id: str
        gpu_s: float
        jobs: list[str]
        tol: float
        rounds: int
        next_round: int
        cells: dict
        spec_off: bool
        long_ctx: bool

        def over_budget(self) -> bool: ...
        def events(
            self,
            kind: str,
            *,
            timing: bool,
            arm: str | None = None,
            cell: str | None = None,
            rounds=None,
        ) -> list[dict]: ...
        def hard(
            self, cells: list[str], arms: tuple[str, ...], *, timing: bool
        ) -> tuple[list[str], list[str]]: ...
        def capture(self, arm: str, cell: str) -> dict | None: ...
        def arm_mode(self, arm: str) -> tuple[bool, str | None]: ...
        def arm_spec(self, row: dict) -> dict: ...
        def run_round(self, rnd: int, arms: list[dict], tag: str = "a") -> None: ...
        def refuse_cancelled(self, j) -> None: ...
        def known_spec_gap(self, name: str) -> dict | None: ...
        def spec_check(
            self, cells, spec_on: bool, counts_of, fail: list[str]
        ) -> dict: ...
        def speed_counts(self, cell: str) -> dict: ...
        def queue_tree(self) -> Path: ...
        def stage_result(
            self,
            name: str,
            fail: list[str],
            infra: list[str],
            numbers: dict,
            inconclusive: list[str] | None = None,
        ) -> dict: ...
        def submit_raw(
            self,
            key: str,
            argv: list[str],
            *,
            timeout_min: float,
            mem_gb: float,
            out_name: str,
            expect_complete: bool = True,
            quiet: bool = False,
            stall_min: float | None = None,
        ) -> dict: ...
