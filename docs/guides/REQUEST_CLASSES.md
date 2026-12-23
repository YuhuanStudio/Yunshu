# Request classes

> Console docs: the translated version of this page is `/docs/developers/request-classes` (source `frontend/docs/developers/request-classes.mdx`).

A Mac serves the person in front of it first. Yunshu has two request classes: **interactive**, the default, and **background**. A background request runs only while no interactive request is being served, and gives its memory up when an interactive one needs it.

## Which requests are background

| Source | How |
|---|---|
| An API key | Set its request class to Background on the console's Keys page, create it with `yunshu keys create NAME --background`, or `"class": "background"` in the [keys API](AUTH_AND_KEYS.md). |
| One request | Send `X-Yunshu-Class: background`. |
| Batches and evals | Always. |
| opencode's title request | Recognized by its exact captured text. |

Claude Code's subagents (`x-claude-code-request-class: subagent`) are interactive: they are never paused or stopped. Only when requests wait at the same time do other interactive requests start first, for 10 seconds at most. With an `X-Yunshu-Class` header that hint is ignored.

A client can only lower itself: `X-Yunshu-Class: interactive` on a background key stays background. An unknown value is a `400`. Realtime sessions are always interactive.

The class of a request is in `x_yunshu.class`, in `GET /v1/yunshu/status`, and in the serve log. Background work that has made no progress for an hour is listed in `long_waits` of the same route (admin only) and gets one warning in the server log.

## What happens on the GPU

- A background text request waits in its model's queue. A streaming client gets progress comments with `"queue_reason": "background"`.
- Its rows run on their own driver, which steps only while nothing interactive is served by any model in the process. An interactive request that arrives waits for the step already on the GPU, never for the background reply.
- Background image, speech and embedding requests wait until nothing interactive is running before they start.
- Under continuous interactive use, background work does not progress. There is no share kept for it.

## What happens to memory

A paused row still holds its memory. When an interactive request is held for memory, the newest background row gives its memory back, one row at a time until the request fits:

- a row that has sent nothing goes back to the queue and starts again from its last stored checkpoint;
- a reply its client gets in one piece (not streamed: batches, evals) starts again by itself; the client sees and pays for one reply;
- a streamed reply that has sent tokens ends with a retryable error.

Background rows use the prefix cache like any other. What they store is not protected as a live conversation, so memory pressure removes it before your conversations.

`YUNSHU_QUEUE_LIMIT` holds for each class on its own, so background work never takes an interactive request's place.

## In the code

`serving/work_scheduler.py` has the rule (`POLICY`) and the process-wide state (`PRESENCE`), `yunshu_gateway/request_class.py` resolves the class, and `batch_runner.py` applies it. Tests: `test_background_scheduling.py`, `test_request_class.py`, `test_interactive_only_unchanged.py`, `test_background_pause_real_model.py`.
