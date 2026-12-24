"""Every request parameter of the installed official SDKs is either modelled or listed here with a reason.

A new SDK release that adds a parameter fails this test, so the field is triaged (implement it, or write down why
it is ignored) instead of being silently dropped by pydantic's default `extra="ignore"`.
"""

import typing

import pytest

pytest.importorskip("openai")
pytest.importorskip("anthropic")

from anthropic.types.beta.message_create_params import (
    MessageCreateParamsBase as BetaMessages,
)  # noqa: E402
from anthropic.types.message_create_params import (
    MessageCreateParamsBase as Messages,  # noqa: E402
)
from openai.types.chat.completion_create_params import (
    CompletionCreateParamsBase as Chat,
)  # noqa: E402
from openai.types.completion_create_params import (
    CompletionCreateParamsBase as Completions,
)  # noqa: E402
from openai.types.responses.response_create_params import (
    ResponseCreateParamsBase as Responses,
)  # noqa: E402

from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
from yunshu_gateway.wire.parsers.completions import CompletionRequest
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
from yunshu_gateway.wire.parsers.responses import ResponsesRequest

HOSTED = "hosted-platform concept with no local meaning (accepted, ignored)"
ACCEPTED_IGNORED = {
    "chat": {
        "service_tier": HOSTED,
        "moderation": HOSTED,
        "safety_identifier": HOSTED,
        "functions": "deprecated by OpenAI in favour of `tools`; KNOWN GAP (see AGENT_COMPAT.md)",
        "function_call": "deprecated by OpenAI in favour of `tool_choice`; KNOWN GAP",
    },
    "responses": {
        "access_programs": HOSTED,
        "moderation": HOSTED,
        "image": "request-level image options (openai 3.50) for the hosted image_generation tool; none apply locally",
        "prompt": "stored prompt templates live on the hosted platform; KNOWN GAP",
        "background_options": "options of hosted background responses (openai 3.58); background runs are not offered locally",
        "storage_routing": "routing for customer-hosted PSP storage of stored responses on the hosted platform; responses are stored locally",
    },
    "messages": {
        "speed": "fast-mode tier of the hosted API",
        "diagnostics": HOSTED,
        "inference_geo": HOSTED,
        "user_profile_id": HOSTED,
        "workspace_id": HOSTED,
    },
    "messages-beta": {
        "diagnostics": HOSTED,
        # anthropic 2.25 (B-553): a continuation token after a stopped reply, and the hosted request
        # timeout; neither is implemented
        "resumption": "no continuation token is issued; the incomplete block is returned as usual (B-553)",
        "server_timeout_minutes": "the hosted service's own deadline; X-Yunshu-Deadline-Ms is ours (B-553)",
        "inference_geo": HOSTED,
        "user_profile_id": HOSTED,
        "workspace_id": HOSTED,
        "betas": "sent as the anthropic-beta header, never in the body",
        "compaction": "server-side compaction beta; Claude Code compacts client-side",
        "fallback_credit_token": HOSTED,
        "fallbacks": "model fallback list of the hosted API",
        "speed": "fast-mode tier of the hosted API",
        "billing_policy": HOSTED,
        "thread": "server-held conversation state of the hosted API (Threads); KNOWN GAP, clients resend history",
    },
    "completions": {},
}
SURFACES = {
    "chat": (Chat, ChatCompletionRequest),
    "responses": (Responses, ResponsesRequest),
    "messages": (Messages, AnthropicMessagesRequest),
    "messages-beta": (BetaMessages, AnthropicMessagesRequest),
    "completions": (Completions, CompletionRequest),
}


@pytest.mark.parametrize("name", sorted(SURFACES))
def test_every_sdk_parameter_is_triaged(name):
    sdk, model = SURFACES[name]
    params = set(typing.get_type_hints(sdk))
    untriaged = params - set(model.model_fields) - set(ACCEPTED_IGNORED[name])
    assert not untriaged, (
        f"{name}: new SDK parameters neither modelled nor triaged: {sorted(untriaged)}"
    )
    stale = set(ACCEPTED_IGNORED[name]) & set(model.model_fields)
    assert not stale, (
        f"{name}: listed as ignored but now modelled, drop from the list: {sorted(stale)}"
    )
