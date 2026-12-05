"""Registers the console's management routers (downloads, cache, logs, QA results) on the app."""

from __future__ import annotations

from fastapi import FastAPI

from .. import log_ring
from . import admin_cache, admin_logs, admin_models, admin_prepare, admin_qa, admin_tune


def register(app: FastAPI) -> None:
    log_ring.install()
    for mod in (
        admin_models,
        admin_prepare,
        admin_cache,
        admin_logs,
        admin_qa,
        admin_tune,
    ):
        app.include_router(mod.router, prefix="/v1")
