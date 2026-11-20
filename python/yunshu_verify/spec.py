"""Test specs: declarative cells in ``specs/*.toml``. A cell names what it covers, the executor that runs it and the
parameters that executor reads; there is no per-model or per-route code.

    [cell.models_list]
    covers = ["route:GET /v1/models"]
    level  = "L1"                   # L0 contract, L1 engaged (the path really ran), L2 quality or performance
    kind   = "http_case"            # the executor, see executors/
    target = ["inproc", "server"]   # where it can run: the in-process app (no model) and/or a served model
    requires = ["chat"]             # model traits (catalog); a model without one gets N/A with the trait named
    est_s  = 2                      # expected wall seconds; a measured overrun is reported, not ignored
    step   = [{method = "GET", path = "/v1/models", expect = [{status = 200}]}]   # http_case parameters
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import PACKAGE_DIR

SPEC_DIR = PACKAGE_DIR / "specs"
LEVELS = {"L0": 0, "L1": 1, "L2": 2}
TARGETS = ("inproc", "server")
TIERS = (
    "quick",
    "merge",
    "release",
    "nightly",
    "bringup",
    "ab",
)  # "ab": cells only `yunshu-verify ab` runs, once per arm
# A cell that does not state `tiers` runs in these (plus bringup when it serves a model). Nightly is opt-in: it has a time budget the whole plan must fit
# (the 27B under 40 minutes), so a cell joins it only by naming it in `tiers`.
DEFAULT_TIERS = ("quick", "merge", "release")
_COMMON = {
    "covers",
    "level",
    "kind",
    "target",
    "requires",
    "tiers",
    "est_s",
    "env",
    "where",
    "where_not",
    "phase",
    "timing",
    "cost",
}


@dataclass(frozen=True)
class Cell:
    id: str
    covers: tuple[str, ...]
    level: str
    kind: str
    file: str = ""
    target: tuple[str, ...] = ("inproc",)
    requires: tuple[str, ...] = ()
    tiers: tuple[str, ...] = DEFAULT_TIERS
    est_s: float = 5.0
    env: tuple[
        tuple[str, str], ...
    ] = ()  # restart-class settings: cells with the same env share one server
    where: tuple[
        tuple[str, tuple[str, ...]], ...
    ] = ()  # item facet filters narrowing `covers`
    where_not: tuple[tuple[str, tuple[str, ...]], ...] = ()
    cost: int = 2  # the cheapest verification tier that can catch this cell's bug: 0 CPU (in-process), 1 a tiny checkpoint, 2 the real model
    timing: bool = False  # a measurement that needs a quiet machine: a contended job makes its PASS INCONCLUSIVE
    params: dict = field(
        default_factory=dict, hash=False, compare=False
    )  # everything the executor reads


def _facets(
    table: dict, where: str, key: str
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    out = []
    for facet, values in (table.get(key) or {}).items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"{where}: {key}.{facet} must be a non-empty list")
        out.append((facet, tuple(values)))
    return tuple(out)


def parse_cell(name: str, cell: dict, file: str) -> Cell:
    where = f"{file}:{name}"
    covers = cell.get("covers")
    if not covers or not isinstance(covers, list):
        raise ValueError(f"{where}: covers must be a non-empty list")
    if cell.get("level") not in LEVELS:
        raise ValueError(f"{where}: level must be one of {sorted(LEVELS)}")
    if not cell.get("kind"):
        raise ValueError(f"{where}: kind (executor) is required")
    target = tuple(cell.get("target", ["inproc"]))
    if not target or any(t not in TARGETS for t in target):
        raise ValueError(f"{where}: target must be a non-empty list of {TARGETS}")
    # a new model's bring-up runs every cell that needs a served model, unless the cell lists its tiers itself
    tiers = tuple(
        cell.get("tiers", DEFAULT_TIERS + (("bringup",) if "server" in target else ()))
    )
    if any(t not in TIERS for t in tiers):
        raise ValueError(f"{where}: tiers must be among {TIERS}")
    if "server" in target and "est_s" not in cell:
        raise ValueError(f"{where}: a cell that runs on a server declares est_s")
    cost = int(cell.get("cost", 0 if "server" not in target else 2))
    if cost not in (0, 1, 2) or (
        cost == 0 and "server" in target and "inproc" not in target
    ):
        raise ValueError(
            f"{where}: cost must be 0 (CPU, in-process), 1 (tiny checkpoint) or 2 (real model)"
        )
    return Cell(
        id=name,
        covers=tuple(covers),
        level=cell["level"],
        kind=cell["kind"],
        file=file,
        target=target,
        requires=tuple(cell.get("requires", ())),
        tiers=tiers,
        est_s=float(cell.get("est_s", 5.0)),
        env=tuple(sorted((k, str(v)) for k, v in (cell.get("env") or {}).items())),
        cost=cost,
        timing=bool(cell.get("timing", False)),
        where=_facets(cell, where, "where"),
        where_not=_facets(cell, where, "where_not"),
        params={k: v for k, v in cell.items() if k not in _COMMON},
    )


def load_cells(directory: Path = SPEC_DIR) -> list[Cell]:
    cells: list[Cell] = []
    seen: set[str] = set()
    for f in sorted(directory.glob("*.toml")):
        for name, cell in (
            tomllib.loads(f.read_text(encoding="utf-8")).get("cell", {}).items()
        ):
            if name in seen:
                raise ValueError(f"duplicate cell id {name}")
            seen.add(name)
            cells.append(parse_cell(name, cell, f.name))
    return cells
