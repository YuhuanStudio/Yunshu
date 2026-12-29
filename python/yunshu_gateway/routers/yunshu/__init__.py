"""Yunshu-native console and operator endpoints (beyond the OpenAI / Anthropic / Ollama specs).

status.py    GET /yunshu/status, /requests/recent, /history, /memory, /host, /requests/history, /spec-decode
config.py    GET /yunshu/config (effective settings and where each value came from; secrets masked)
requests.py  GET /requests, GET|DELETE /requests/{id}
model_ops.py POST /yunshu/warmup, models register / cancel, GET models/impact
cache.py     GET /yunshu/cache, POST /yunshu/cache/clear
bundle.py    GET /yunshu/bundle, /yunshu/bundle/manifest
leases.py    GET|POST /yunshu/leases, GET|DELETE /yunshu/leases/{id} (memory and GPU time of jobs outside the server; internal)
maintenance.py GET|POST /yunshu/maintenance (pause serving: unload every model, inference 503, gateway up)

Access is two rules, not one. Inference (``/yunshu/status``, ``/requests/recent``, the ``/requests``
routes, ``/yunshu/config`` with no auth configured) follows the inference endpoints and is open to
anyone who can reach the port. Everything else here asks for more: ``can_manage_models``,
``can_unload_models`` or ``admin``. With no auth configured that is granted only to a caller from
this machine (``local_operator``: the console, ``curl`` on loopback); a remote one gets a 401 saying
to set a token. With ``YUNSHU_AUTH_TOKEN`` or stored keys, every route including inference needs a
credential, and these need an ``admin``-scope key. Pinned by ``tests/unit/test_yunshu_operator_access.py``.
"""

from fastapi import APIRouter

from . import (
    bundle,
    cache,
    config,
    icons,
    leases,
    maintenance,
    model_ops,
    requests,
    status,
)

router = APIRouter(tags=["yunshu"])
for _part in (
    status,
    config,
    icons,
    requests,
    model_ops,
    cache,
    bundle,
    maintenance,
    leases,
):
    router.include_router(_part.router)
