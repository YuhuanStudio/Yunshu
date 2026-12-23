"""Machine and install checks: can this Mac serve, and if not, what to do (``yunshu doctor``, the diagnostics bundle).

Every check returns a status (ok / warn / fail), what was found, and for anything not ok, the fix. The CLI
renders them; ``/v1/yunshu/bundle`` embeds them. They live here, not in the CLI, so the gateway never imports it.
"""

from __future__ import annotations

from yunshu_engine import paths

from .common import Check
from .models import check_model, check_models_dir, check_sampling, check_speculative
from .runtime import (
    check_api_features,
    check_code_execution,
    check_port,
    check_service,
    check_settings,
)
from .storage import (
    check_cache_integrity,
    check_disk_budget,
    check_downloads,
    check_local_api_storage,
    check_placement,
    check_prefix_disk,
    check_prefix_tiers,
)
from .system import (
    check_extras,
    check_memory,
    check_mlx,
    check_platform,
    check_python,
    check_versions,
)

__all__ = [
    "Check",
    "check_model",
    "check_port",
    "check_sampling",
    "check_speculative",
    "run_checks",
]


def run_checks(
    model: str | None, host: str, port: int, *, no_metal: bool = False
) -> list[Check]:
    checks = check_platform()
    checks.append(check_python())
    if any(c.status == "fail" for c in checks):
        return checks
    info: dict
    if no_metal:
        mlx_checks, info = (
            [
                Check(
                    "mlx",
                    "warn",
                    "Metal probe skipped",
                    "Run `yunshu doctor` for the Metal availability check.",
                )
            ],
            {},
        )
    else:
        mlx_checks, info = check_mlx()
    checks += mlx_checks
    checks.append(check_memory(info))
    checks += check_versions()
    checks += check_extras()
    checks += check_settings()
    checks += check_models_dir(paths.models_dir())
    checks += check_downloads(paths.models_dir())
    checks += check_disk_budget(paths.models_dir())
    checks += check_cache_integrity()
    checks += check_placement(paths.models_dir(), paths.apc_dir())
    checks += check_api_features(host)
    checks.append(check_code_execution())
    checks += check_local_api_storage()
    if model:
        checks += check_model(model, info, metadata_only=no_metal, hub=True)
        checks += check_sampling(model)
        if not no_metal:
            checks += check_speculative(model)
    checks.append(check_port(host, port))
    checks.append(check_prefix_disk())
    tiers = check_prefix_tiers()
    if tiers is not None:
        checks.append(tiers)
    checks.append(check_service())
    return checks
