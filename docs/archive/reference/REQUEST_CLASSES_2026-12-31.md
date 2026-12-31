# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/developers/request-classes.mdx).

# Request classes

> Console docs: the translated version of this page is `/docs/developers/request-classes` (source `frontend/docs/developers/request-classes.mdx`).

A Mac serves the person in front of it first. Yunshu has two request classes: **interactive**, the default, and **background**. A background request runs only while no interactive request is being served, and gives its memory up when an interactive one needs it.

## Which requests are background

| Source | How |
|---|---|
| An API key | Set its request class to **Can wait** on the console's Keys page, create it with `yunshu keys create NAME --background`, or `"class": "background"` in the [keys API](../../guides/AUTH_AND_KEYS.md). |
| One request | Send `X-Yunshu-Class: background`. |
| Batches and evals | Always. |
| opencode's title request | Recognized by its exact captured text. |

Claude Code's subagents (`x-claude-code-request-class: subagent`) are interactive: they are never paused or stopped. Only when requests wait at the same time do other interactive requests start first, for 10 seconds at most. With an `X-Yunshu-Class` header that hint is ignored.

A client can only lower itself: `X-Yunshu-Class: interactive` on a background key stays background. An unknown value is a `400`. Realtime sessions are always interactive.

The class of a request is in `x_yunshu.class`, in `GET /v1/yunshu/status`, and in the serve log. Background work that has made no progress for an hour is listed in `long_waits` of the same route (admin only) and gets one warning in the server log.

## Changing it while it runs

`PATCH /v1/requests/{id}` with `{"class": "background"}` or `{"class": "interactive"}` changes a request that waits or runs; `{id}` is the `X-Request-Id` you sent. On the console: **Let it wait** and **Back to normal** in the menu of a row on the Requests page, and the **Can wait** switch beside the button in the Studio (it may be changed while the picture, speech or clip is made).

The change counts at once. A reply that can wait stops at its last token and goes on from there, with the same text, once nothing interactive is served, also when it had to give its memory up meanwhile; without room for the copy of its state it runs on until there is. A picture, a speech reply or a clip stops between two steps. There is no "to the front": let the other request wait instead.

A key may change its own requests. What a key's class, the header or an admin made background only an admin makes interactive. One request changes sides at most once a second.

## What happens on the GPU

- A background text request waits in its model's queue. A streaming client gets progress comments with `"queue_reason": "background"`.
- Its rows run on their own driver, which steps only while nothing interactive is served by any model in the process. An interactive request that arrives waits for the step already on the GPU, never for the background reply. Whether somebody came is asked again after each admission (restoring a long prompt from the cache is one call).
- A new background turn does not begin until `YUNSHU_BACKGROUND_LINGER_S` (1.5 s) have passed since a person was last here, so the next call of an agent's tool loop or a quick follow-up does not land in the middle of one. A turn that has waited 3 minutes starts in the next gap between two requests all the same, if there is one. "A person" is a chat, completion, Responses or Messages request, or a voice session that speaks or is spoken to; embeddings, rerank, moderation and the console's own probes do not count. A turn that has begun is not held by this.
- A forward cannot be left once it is submitted, so a background row reads its prompt in short steps: about 0.1 s each while a person was here in the last 10 minutes, about 0.3 s after that. This holds for the packed Qwen3.5 layer, where a different cut gives the same bits. Flash-Next (Qwen4), the generic layer and an unquantized Qwen3.5 would answer otherwise, so their background rows keep their own sizes and a person who arrives there waits for their long step. At 200K tokens the short steps about halve background prefill speed. Restoring a long prompt from the prefix cache is one call (0.2 to 0.5 s measured at 200K tokens) that an arriving request waits out.
- Background image, video, speech and embedding requests wait until nothing interactive is running before they start, and pause between two steps when something interactive arrives. One that an interactive request waits for (the same model makes one picture at a time, or memory is short) goes on.
- While serving is paused with a waiting time (`POST /v1/yunshu/maintenance` with `wait_s`), a request with the `X-Yunshu-Class: background` header is held until the pause ends and is not counted in `paused.waiting`. The class of a key alone is not known at that point.
- Under continuous interactive use, background work does not progress. There is no share kept for it. A turn that has waited 3 minutes takes the next gap between requests, but where requests leave no gap at all (two agents side by side) it does not start: there is no promised longest wait.

## What happens to memory

A paused row still holds its memory. When an interactive request is held for memory, the newest background row gives its memory back, one row at a time until the request fits:

- a row that has sent nothing goes back to the queue and starts again from its last stored checkpoint;
- a reply in progress, streamed or not, is paused: it gives its memory back, and when there is room it reads its prompt and its own tokens again and goes on from the last one, with the same text. The client sees nothing but the pause.

A reply ends with a retryable error (`503`) only when its model has to leave memory for another one, or when it cannot be read again (audio output of an omni model).

Background rows use the prefix cache like any other. What they store is not protected as a live conversation, so memory pressure removes it before your conversations.

`YUNSHU_QUEUE_LIMIT` holds for each class on its own, so background work never takes an interactive request's place.

## In the code

`serving/work_scheduler.py` has the rule (`POLICY`) and the process-wide state (`PRESENCE`), `yunshu_gateway/request_class.py` resolves the class, and `batch_runner.py` applies it (`RoundDriver.hand_over` moves a running row). Tests: `test_background_scheduling.py`, `test_request_class.py`, `test_interactive_only_unchanged.py`, `test_can_wait.py`, `test_row_hand_over.py`, `test_background_pause_real_model.py`.
