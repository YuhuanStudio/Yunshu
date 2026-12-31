"""DeepSeek Harness (MIT, npm ``@deepseek-ai/dsh``): the config of its ``acp`` profile, for its entry in ``acp_agents``.

A private ``DSH_HOME`` holds the profile; its ``cordis.patch.yml`` adds one provider, Yunshu's own OpenAI-compatible
endpoint (``llm-pi-ai`` route, protocol ``openai-completions``). The session then picks that model.

Its approval policy asks only for what its sandbox refuses. Under ``workspace-write`` that is nothing inside the project,
so the sandbox is ``read-only``: every write, and every command that changes something, asks to leave it. A command that
changes nothing runs without asking, network requests included.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..harness import SessionSpec

PROFILE = "acp"


def patch(s: SessionSpec) -> list[dict]:
    return [
        {
            "id": "llm-pi-ai",
            "config": {
                "providers": {
                    "yunshu": {
                        "api": "openai-completions",
                        "baseURL": s.engine_url.rstrip("/") + "/v1",
                        "apiKeyEnv": "YS_AGENT_API_KEY",
                        "models": [
                            {
                                "id": s.model,
                                "name": s.model,
                                "contextWindow": s.context,
                                "maxTokens": min(s.max_output, 32768),
                            }
                        ],
                    }
                }
            },
        },
        {
            "id": "agent-default-model",
            "config": {"provider": "yunshu", "model": s.model},
        },
    ]


def setup(spec: SessionSpec, home: Path) -> dict[str, str]:
    root = spec.home / "dsh"
    profile = root / "profiles" / PROFILE
    profile.mkdir(parents=True, exist_ok=True)
    # The patch layer is the user's own layer of the profile; the shipped profile is initialised by dsh on first boot.
    # JSON is valid YAML, so no YAML library is needed and quoting is exact.
    (profile / "cordis.patch.yml").write_text(
        "# Written by the Yunshu console for each session.\n"
        + json.dumps(patch(spec))
        + "\n"
    )
    return {
        "DSH_HOME": str(root),
        "YS_AGENT_API_KEY": spec.api_key or "none",
        "DSH_PERMISSION_MODE": "read-only",
    }
