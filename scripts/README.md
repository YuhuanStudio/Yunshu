# scripts/ layout

`yunshu-verify` (python/yunshu_verify) is the one entry point for verification, A/B and release gates;
`scripts/dev/` holds the tooling the lead and CI use. Run scripts from the repo root with `PYTHONPATH=.`.

| Folder | What is in it |
|---|---|
| `gen_*.py` | write the generated documents: settings, architectures, models |
| `convert_*.py` | make an MLX checkpoint of a model |
| `dev/` | tools for work on this repository: the queue for the GPU, type and format gates, CI helpers |
| `realmodel/` | checks against real checkpoints |
| `verify/`, `validate/`, `kldcap/` | parts of the verification tool that run on their own |
| `docs/` | take the pictures of the documents |
| `release/`, `vendor/` | release steps; what is taken from other projects and at which commit |
| `servedev/` | testing beside a server that is in use |
| `data/` | the texts quality is measured on |
| `research/` | measurements and comparisons other parts still use |

## Conventions

- Run from the repo root; scripts use repo-relative paths (`reference/...`).
- GPU work goes through `scripts/dev/gpuq` or `yunshu-verify`; tests through `scripts/dev/m3run`.
