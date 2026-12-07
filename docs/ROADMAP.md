# Roadmap and proposals


> Console docs: the maintained, translated version of this page is `/docs/developers/roadmap` (source `frontend/docs/developers/roadmap.mdx`). This file stays as the repository-side reference read by tooling.
Yunshu prioritizes fast local LLM/VLM inference on Apple Silicon: decode speed,
cold and cached first-token latency, prefix reuse, and complete client behavior.
Qwen3.8-27B is the first tuned model; Qwen4-35B-A3B and Qwen3.8-Flash-Next are the other first-tier models. This page records direction, not dates or
claims that work has shipped. Released behavior belongs in CHANGELOG; measured
results belong in BENCHMARKS and PERF_TREND.

## Where 0.1.8 stands relative to 0.2.0

Release 0.1.8 carries internal changes of the size a 0.2.0 would announce: the round driver is the single serving
path for text and vision models, model families are packages of shared blocks with declared manifests
([ARCHITECTURES](ARCHITECTURES.md)), the quality gate (per-token KLD, regret and top-1 against an fp32 reference)
replaces bit identity as the ship criterion, and Qwen4-35B-A3B is supported first-class. The formal 0.2.0 follows when
the remaining work lands: the cells where Yunshu is still behind oMLX on the same M5 Max (decode after 8K, cold TTFT at 128K and
the other negative rows in the CHANGELOG `[0.1.8]` table "Qwen4-35B-A3B oQ4e"), the Flash-Next qualified paths, and the
serve-and-develop loop ([guide](guides/SERVE_AND_DEVELOP.md)), which is still waiting. This is direction, not a date.

## Priorities

| Priority | Work | Completion evidence |
|---|---|---|
| Now | Close measured long-context gaps in 27B and Flash-Next | Cold/warm/follow-up TTFT and decode compared separately at 32K/64K/128K; see [current gaps](BENCHMARKS.md#where-yunshu-stands) |
| Next | Apple Silicon portability evidence | Recorded M1–M5 / macOS checks distinguish passed, failed and untested combinations |
| Next | Model/client capability evidence | Checkpoint- and client-version-specific results; unsupported features give actionable errors |
| Next | Reproducible performance publication | Same-checkpoint cold/warm/turn-2 runs with correctness checks and raw receipt links |
| Later | Broader model tuning | Measured end-to-end gains without reducing output correctness |

Audio, speech, image/video generation and embeddings remain supported
capabilities. Shared-path regressions and explicitly prioritized work take
precedence. Distributed serving and multi-tenant infrastructure are outside scope.

## Lightweight RFC process

Routine fixes use the contribution/review process. For substantial changes to
public APIs, settings, cache formats, supported hardware or architecture, record
a proposal before implementation with:

- User problem and concrete proposed behavior.
- Scope, alternatives and reasons for the choice.
- Compatibility, migration, privacy and failure behavior.
- Correctness checks, measurement that decides success and rollback plan.
- Owner, status (proposed / accepted / implemented / superseded) and decision rationale.

Use an existing discussion or a reviewable Markdown proposal; no new issue is
required for a small fix. Maintainers record the decision where the proposal is
reviewed. Accepted is not shipped: close it with implementation and validation
links. Private vulnerability details follow SECURITY.md instead.

## Decisions and maintenance

Contributors own the quality and explanation of their changes. Maintainers review
scope, compatibility and evidence; repository administrators control merges,
release publication and access. Reviewers should identify unresolved objections
and record the chosen tradeoff. Governance changes need an explicit maintainer
review; this document does not grant repository permissions or create new roles.
