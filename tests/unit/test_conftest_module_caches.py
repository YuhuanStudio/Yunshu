"""The autouse ``_clear_module_caches`` fixture: a cache one test fills is empty for the next.

The fixture is run by hand, so the check holds whatever runs before it and on whichever worker."""

from __future__ import annotations

import inspect

from yunshu_gateway import stored_responses
from yunshu_gateway.server_tools import search


def _conftest(request):
    return next(
        p
        for p in request.config.pluginmanager.get_plugins()
        if str(getattr(p, "__file__", "")).endswith("tests/unit/conftest.py")
    )


def _fill():
    stored_responses._response_store["resp_leak_probe"] = {"id": "resp_leak_probe"}
    search._search_cache[("leak-probe",)] = (0.0, "q", [])


def test_the_process_global_caches_start_and_end_empty(request):
    fixture = inspect.unwrap(_conftest(request)._clear_module_caches)
    for ran in (fixture(), fixture()):
        _fill()  # what an earlier test left
        next(ran)
        assert not stored_responses._response_store and not search._search_cache
        _fill()
        next(ran, None)
        assert not stored_responses._response_store and not search._search_cache
