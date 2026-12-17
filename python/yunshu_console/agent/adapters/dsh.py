"""DeepSeek Harness (MIT, npm ``@deepseek-ai/dsh``) through its ``acp`` profile (Agent Client Protocol on stdio).

A private ``DSH_HOME`` under the console's agent directory holds the profile; its ``cordis.patch.yml`` adds one provider,
Yunshu's own OpenAI-compatible endpoint (``llm-pi-ai`` route, protocol ``openai-completions``), and makes it the default model.
The profile's own approval policy is ``ask``: writes and shell commands arrive as ACP permission requests.
"""

from __future__ import annotations

import json

from ..harness import Adapter, Emit, HarnessError, HarnessProcess, SessionSpec
from .acp import AcpProcess

PROFILE = "acp"


def _yaml(value: object) -> str:
    """JSON is valid YAML: the patch is written as JSON flow so no YAML library is needed and quoting is exact."""
    return json.dumps(value)


class DshProcess(AcpProcess):
    def patch(self) -> list[dict]:
        s = self.spec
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

    def prepare(self) -> dict[str, str]:
        home = self.spec.home / "dsh"
        profile = home / "profiles" / PROFILE
        profile.mkdir(parents=True, exist_ok=True)
        # The patch layer is the user's own layer of the profile; the shipped profile is initialised by dsh on first boot.
        (profile / "cordis.patch.yml").write_text(
            "# Written by the Yunshu console for each session.\n"
            + _yaml(self.patch())
            + "\n"
        )
        env = {
            "DSH_HOME": str(home),
            "YS_AGENT_API_KEY": self.spec.api_key or "none",
            "DSH_PERMISSION_MODE": "workspace-write",
        }
        return env

    def launch_args(self) -> list[str]:
        return ["--profile", PROFILE]


class DshAdapter(Adapter):
    name = "dsh"
    label = "DeepSeek Harness"
    package = "@deepseek-ai/dsh@latest"  # only a prerelease is tagged; a bare name matches no version for npx
    binary = "dsh"

    def install_hint(self) -> str | None:
        return "npm install -g @deepseek-ai/dsh  (Node 24.22.3 or newer, or 26.13.1 or newer)"

    def create(self, spec: SessionSpec, emit: Emit) -> HarnessProcess:
        argv, _via = self.executable()
        if not argv:
            raise HarnessError("dsh is not installed (npm install -g @deepseek-ai/dsh)")
        return DshProcess(spec, emit, argv)


def new_adapter() -> Adapter:
    return DshAdapter()
