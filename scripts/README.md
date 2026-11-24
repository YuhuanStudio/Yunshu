# scripts/ layout

`yunshu-verify` (python/yunshu_verify) is the one entry point for verification, A/B and release gates;
`scripts/dev/` holds the tooling the lead and CI use. Run scripts from the repo root with `PYTHONPATH=.`.

```
scripts/
  gen_config_docs.py   # regenerates docs/CONFIGURATION.md from the settings registry (drift-tested)
  gen_arch_docs.py     # regenerates the architecture tables in docs
  dev/         # gpuq (GPU queue), m3run, ci-local, mypy_gate, research_index, tree gc, wrappers
  verify/      # legacy verify_*.py gates still being migrated into verify cells (python/yunshu_verify/parity.toml)
  validate/    # model-specific validation scripts (also listed as legacy items)
  realmodel/   # real-model smoke / integration drivers (test_real_model.py is the CLAUDE.md smoke)
  servedev/    # the serve-and-develop line
  kldcap/      # KL-divergence reference capture (feeds abkld / refcache)
  release/     # release gate, notes, packaging checks
  vendor/      # vendor.json tracking (`just vendor-check`)
  tools/       # one-off model tools (quality comparison, MTP weight extraction)
  docs/        # console screenshot helpers
  research/    # kernel probes, comparison harnesses, soaks, dev_probes/ (archived one-off probes)
```

## Conventions

- Run from the repo root; scripts use repo-relative paths (`reference/...`).
- GPU work goes through `scripts/dev/gpuq` or `yunshu-verify`; tests through `scripts/dev/m3run`.
- The oMLX comparison env is `.venvs/omlx` (`OMLX_PYTHON=.venvs/omlx/bin/python`).
