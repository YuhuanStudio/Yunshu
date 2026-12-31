# Roadmap and proposals


> Console docs: the maintained, translated version of this page is `/docs/developers/roadmap` (source `frontend/docs/developers/roadmap.mdx`). This file stays as the repository-side reference read by tooling.

Yunshu is an AI workbench that runs on your own Mac, on top of an inference engine of its own. 0.2.0 is the first version of the workbench. This page records direction, not dates or promises; what has shipped is in the changelog.

## Where it is going

- Your data kept by Yunshu itself instead of the browser.
- People of one household, each with their own space.
- Models in the cloud beside the ones on your Mac.
- A desktop app.

## The engine

The engine stays the fast, local part: decode speed, time to first token cold and cached, prefix reuse, several requests at once, and complete client behavior, without lowering the quality of answers. Measured results, also where Yunshu is behind, are in [Benchmarks](BENCHMARKS.md).

## Lightweight RFC process

Routine fixes go through the normal review (see [Contributing](../CONTRIBUTING.md)). For a substantial change to public APIs, settings, cache formats, supported hardware or the architecture, write a proposal first:

- the problem and the behavior you propose;
- scope, alternatives and why this one;
- compatibility, migration, privacy and failure behavior;
- how it is checked, what measurement decides, and how to roll back;
- owner and status (proposed, accepted, implemented or superseded).

Accepted is not shipped: close a proposal with links to the implementation and its validation. Vulnerabilities are reported as `SECURITY.md` says, not as a public proposal.
