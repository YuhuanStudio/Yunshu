# Yunshu command runner
# Usage: just <recipe>

set dotenv-load

default:
    @just --list

# ── Setup ──

# The dev interpreter is Python 3.14 (requires-python stays >=3.13; CI also tests 3.13).
setup:
    uv sync --python 3.14 --all-extras --dev

# ── Build ──
# No build step for kernels: the Metal kernels in python/yunshu_engine/kernels/ are
# compiled at runtime by mx.fast.metal_kernel.

build: build-python

build-python:
    uv sync --python 3.14


# ── Test ──

test: test-unit

# Parallel like scripts/dev/ci-local: work-stealing xdist workers (the M3 full-suite command), then the serial-marked tests alone.
test-unit:
    uv run pytest tests/ -q -n 12 --dist worksteal -m "not serial and not fullcmp_e2e"
    uv run pytest tests/ -q -m serial

# One tier of tests/unit (the rule is tests/support/tiers.py; `python3 scripts/dev/test_tiers.py` counts them): cpu runs on any host, mlx / e2e / gpu need the M3 or M5.
test-tier TIER:
    uv run pytest tests/unit -q -n 12 --dist worksteal -m "{{ TIER }} and not serial and not fullcmp_e2e"

test-integration:
    uv run pytest tests/integration -v

test-single FILE:
    uv run pytest {{ FILE }} -v

# ── Lint ──

lint:
    uv run ruff check python/ tests/
    uv run python scripts/dev/mypy_gate.py

format:
    uv run ruff format python/ tests/

# ── Run ──
# Set YUNSHU_MODEL to a local MLX model path (via .env or the env). For the omni
# use case, prefer multi-model mode so brain + VLM + ASR + TTS can co-reside.

dev:
    uv run uvicorn --app-dir python yunshu_gateway.main:app --host 127.0.0.1 --port 8000

# Multi-model mode (discovers all models in ./models/)
dev-multi:
    YUNSHU_MULTI_MODEL=1 YUNSHU_MODELS_DIR=./models uv run uvicorn --app-dir python yunshu_gateway.main:app --host 127.0.0.1 --port 8000

# Load a specific model
dev-model MODEL:
    YUNSHU_MODEL=./models/{{ MODEL }} uv run uvicorn --app-dir python yunshu_gateway.main:app --host 127.0.0.1 --port 8000

# CLI
cli *ARGS:
    uv run python -m yunshu_cli {{ ARGS }}

# Release artifacts: sdist + wheel in dist/, metadata checked (see RELEASING.md)
dist:
    rm -rf dist && uv build && uvx twine check dist/*

# What changed upstream for vendored kernels, watched repos and pinned packages
vendor-check *args:
    uv run python scripts/vendor/check_upstream.py {{args}}

# Review (--dry-run) or re-import one vendored kernel from upstream: just vendor-sync omlx/verify_qmm --to <rev>
vendor-sync *args:
    uv run python scripts/vendor/vendor_sync.py {{args}}
