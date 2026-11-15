"""Yunshu verification: one coverage manifest, one result store, one CLI.

The package is a development tool (not shipped in the wheel). ``manifest`` builds the list of everything that
must be verified from the code's own registries; ``coverage`` maps each item to a test spec or a written exclusion
and fails on anything unmapped; ``store`` is the schema of the result store. See docs/guides/VERIFICATION.md.
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
