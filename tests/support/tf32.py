"""Run a test in a process of its own with MLX's TF32 off.

M5's NAX computes fp32 matmuls in TF32, so two ways of splitting the same work differ by more than a test that
compares fp32 activations allows. MLX reads the switch once, when it starts, and a switch left in the suite's process
would change every later test: hence a child process."""

from __future__ import annotations

import functools
import os
import subprocess
import sys


def without_tf32(test):
    """The decorated test, run by a child pytest with ``MLX_ENABLE_TF32=0``; its failure is the test's."""
    name = test.__name__

    @functools.wraps(test)
    def run(*args, **kwargs):
        if os.environ.get("MLX_ENABLE_TF32") == "0":
            return test(*args, **kwargs)
        node = f"{test.__globals__['__file__']}::{name}"
        child = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rs",
                "-p",
                "no:cacheprovider",
                node,
            ],
            env={**os.environ, "MLX_ENABLE_TF32": "0"},
            capture_output=True,
            text=True,
            timeout=600,
        )
        if child.returncode:
            raise AssertionError(child.stdout[-6000:] + child.stderr[-2000:])
        if " passed" not in child.stdout:
            import pytest

            pytest.skip("skipped in the TF32-off process: " + child.stdout[-600:])

    return run
