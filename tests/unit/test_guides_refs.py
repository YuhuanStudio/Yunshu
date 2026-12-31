"""Every docs/guides page: local links resolve, and repo paths named in backticks exist."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = sorted((ROOT / "docs" / "guides").glob("*.md"))
PATH_ROOTS = (
    "python/",
    "scripts/",
    "tests/",
    "docs/",
    "frontend/",
    "kernels/",
    "yunshu_engine/",
    "yunshu_gateway/",
    "yunshu_cli/",
    "yunshu_kv/",
    "yunshu_control/",
)
# Paths a guide may name that are generated, per-machine, or deliberately historical.
PATH_ALLOW = (
    "test_x.py",
    "research/",
    "GPUQ_DIR/",
    "YUNSHU_HOME/",
    "docs/reports/raw/",
    "~/",
    "/Volumes/",
    "/Users/",
)
SUFFIX = r"(?:py|md|sh|json|tsv|toml|yml|yaml|metal|mdx|txt)"


# Guides other owners hold for a rewrite on 2026-11-27: their stale paths are tracked here, not fixed
# in this slice. Shrink only; delete an entry when the page is fixed.
KNOWN_STALE = {
    "API_SURFACE.md": {"scripts/audit_closure.py", "wire/chat_chunks.py"},
    "MODEL_BRINGUP.md": {"mlx_vlm/apc.py"},
}


def _is_placeholder(p: str) -> bool:
    return any(c in p for c in "*<>{}$|") or p.endswith("/...")


@pytest.mark.parametrize("path", GUIDES, ids=lambda p: p.name)
def test_guide_links_resolve(path):
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        url = urlsplit(target)
        if url.scheme or not url.path:
            continue
        linked = path.parent / unquote(url.path)
        assert linked.exists(), f"{path.name}: broken link {target}"


def _resolve(p: str) -> bool:
    """A path is real when it exists from the repo root, or under any package / scripts / tests dir (guides abbreviate)."""
    if (ROOT / p).exists():
        return True
    p = p.removeprefix("./")
    return any(
        any(ROOT.glob(f"{base}/**/{p}"))
        for base in ("python", "scripts", "tests", "docs", "catalog", "frontend")
    )


@pytest.mark.parametrize("path", GUIDES, ids=lambda p: p.name)
def test_guide_repo_paths_exist(path):
    """Backticked paths under a repo root (python/, scripts/, tests/, docs/ ...) and bare *.py/*.metal names must exist."""
    missing = []
    # An external source citation can name files in that source's repository.
    text = re.sub(r"\[[^\]\n]*\]\(https?://[^)]+\)", "", path.read_text())
    for tok in re.findall(r"`([^`\n]+)`", text):
        for p in re.findall(rf"[\w./-]+\.{SUFFIX}\b", tok):
            if (
                p.startswith(("http", "~", "/"))
                or "$" + p
                in tok  # under a variable's directory: the machine's, not the repo's
                or any(a in p for a in PATH_ALLOW)
                or _is_placeholder(p)
            ):
                continue
            if "/" in p and not p.startswith(PATH_ROOTS) and not (ROOT / p).exists():
                # relative to a package (kernels/x.py): checked below
                if not _resolve(p):
                    missing.append(p)
                continue
            if "/" not in p and not p.endswith((".py", ".metal")):
                continue  # bare json / md names are artifacts or files named in prose
            if not _resolve(p):
                missing.append(p)
    missing = [m for m in missing if m not in KNOWN_STALE.get(path.name, ())]
    assert not missing, f"{path.name}: named paths do not exist: {sorted(set(missing))}"
