# Web search and fetch

> Console docs: the maintained, translated version of this page is `/docs/guides/web-search` (source `frontend/docs/guides/web-search.mdx`). This file stays as the repository-side reference read by tooling.
> The console's Docs section carries this guide in English, 繁體中文 and 简体中文 ([`frontend/docs/guides/web-search.mdx`](../../frontend/docs/guides/web-search.mdx)); this file is its GitHub-facing counterpart.

Chat Completions takes `web_search_options` (`{}` is enough; `search_context_size` and `user_location` are read): the server searches inside
the generation loop and the reply's `message.annotations` carry `url_citation` entries whose indices point into `message.content`.
A stream adds a chunk with `x_yunshu.web_search` (`searching` / `completed`, `query`) per search and one `annotations` delta before the
last chunk. The *Web search* switch of the console's chat sends this (or the Responses / Messages tool on those formats).

Coding agents can request server-side search through Responses `web_search` /
`web_search_preview` or Anthropic `web_search_20250305`. Anthropic also supports
`web_fetch_20250910`. Results use their dialect's tool-result and citation structures.
See [agent compatibility](AGENT_COMPAT.md) for client coverage and limitations.

A Responses request may carry `web_search` together with the client's own freeform custom or namespace tools (every Codex request
that enables web search). The server-tool loop reads such a round like any other Responses stream; it used to discard it and end
the response with `response.failed` ("generation failed").

## Select providers

`YUNSHU_WEB_SEARCH_PROVIDER=auto` runs the keyless sources and configured keyed
providers in parallel, with deduplication, reciprocal-rank fusion and provider
health backoff. With no keys and no settings changed the keyless set is Wikipedia
plus the weather and news feeds (wttr.in, Google News RSS). DuckDuckGo HTML is
**opt-in**: `YUNSHU_WEB_DDG=1` adds it, because it answered an anomaly challenge to
every request from this host (2026-12-14, 20/20), so it is off by default.
SearXNG is optional; configure an instance explicitly to use it.

```bash
yunshu serve -m <model> --set web_search_provider=auto
# Disable server-side search:
yunshu serve -m <model> --set web_search_provider=none
```

Available selectors include `searxng`, `brave`, `tavily`, `exa`, `serper`, `perplexity`,
`ddg_html`, `wikipedia`, `mojeek`, `marginalia` and `mwmbl`. Keyed services require
credentials; consult [Configuration](../CONFIGURATION.md). Mwmbl is an explicit
noncommercial opt-in (`YUNSHU_WEB_MWMBL`), with attribution/share-alike terms.
`YUNSHU_WEB_KEYLESS=0` disables the keyless sources. Provider health is available
through `yunshu config` and `/tavily/providers` without storing query text in the
health snapshot.

## Free sources first, paid providers as fallback

In the default automatic mode the free sources run together and answer first (SearXNG, Wikipedia, Marginalia and the other keyless ones). The paid or
metered providers (Tavily, Brave, Exa, Serper, Perplexity, Mojeek) are asked only when the free sources return fewer than three
results. Each metered provider also takes at most `YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT` calls a day (default 30; `0` removes the cap),
so a free plan with a monthly quota, such as Tavily's, lasts the month. Past the limit that provider is skipped until the next day and
the free sources carry on; the day's count survives a restart.

Settings > Web search shows each provider's calls today next to its success rate, so you can see where the quota goes:

## Weather and news

Two keyless live-data sources join automatic search for the questions they answer: wttr.in for weather (the reply carries now,
today and tomorrow) and Google News RSS for news and time-sensitive questions (edition chosen from the query's script). A cheap
pattern decides which questions reach them; the weather source leads the fused list. DuckDuckGo's HTML endpoint answered a bot
challenge to every request from the test host, so it is opt-in (`YUNSHU_WEB_DDG=1`). When a weather question's results carry no
temperature, the top page is read once (one page, 3 s).

## Responses: file_search and image_generation

`{"type": "file_search"}` searches the files you uploaded (text and PDF text layer): name file ids in `file_ids` or `vector_store_ids`,
or omit them to search every file you can read (vector stores are not served; another id is a 400). Results come back as a
`file_search_call` item and `file_citation` annotations. `{"type": "image_generation"}` runs the loaded image model and returns an
`image_generation_call` item whose `result` is the base64 PNG.

## Search providers page

Console > Settings > Web search lists every provider with its licence terms, whether it is in use, its live success rate and last error,
an on/off switch (`YUNSHU_WEB_SEARCH_DISABLED`), a write-only key field and a *Test* button that runs one query through that provider
(`GET /v1/yunshu/search/providers`, `POST /v1/yunshu/search/test`).

## Fetch and privacy

Queries, destination URLs and the client's IP leave the Mac to reach providers/pages.
Search is not offline inference. `YUNSHU_WEB_FETCH=0` disables server-side fetch.
Fetch blocks private, loopback and link-local addresses by default, including after
DNS resolution and redirects; keep `YUNSHU_WEB_FETCH_ALLOW_PRIVATE` off for this policy.
Download authorization/API-key/cookie headers are dropped across origin-changing redirects.
Body, timeout and extracted-text limits are registered settings.

Plain Tavily search uses lexical ranking and deduplication without an LLM. Optional
answers and research synthesis use the served chat model. Origin-page enrichment is
an opt-in (`YUNSHU_WEB_RESEARCH`); model-backed enrichment never loads a second model
implicitly. Optional Chromium rendering is off by default and requires the
`web-render` extra plus an installed browser.

## Tavily-compatible clients

The local retrieval API is mounted at `http://127.0.0.1:8000/tavily`, with search,
extract, crawl, map, research, feedback, logs, usage and provider routes. Native MCP
is at `/tavily/mcp`. It is a local implementation: cloud credit billing and proprietary
ranking/research behavior are not reproduced. For SDK configuration, authentication,
limits and reproducible checks, see [Tavily API](TAVILY.md).
