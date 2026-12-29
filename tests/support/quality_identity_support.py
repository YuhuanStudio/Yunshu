"""Isolated source mutations for capture identity tests; never edit live records."""

import ast
import shutil
import zipfile
from pathlib import Path

from kldcap import qidentity


def frozen_sources(tmp_path, monkeypatch):
    """The cleaned sources of e8f5042c7, independent of today's capture code.

    A frozen copy is necessary: a source edit must invalidate its real users,
    while naming an unchanged old arm must remain stable. Never open the live
    capture directory or rewrite qidentity_baseline.json to make these agree.
    """
    fixture = (
        Path(__file__).resolve().parents[1] / "fixtures/quality_identity_sources.zip"
    )
    scripts = tmp_path / "scripts"
    with zipfile.ZipFile(fixture) as archive:
        archive.extractall(scripts)
    monkeypatch.setattr(qidentity, "HERE", scripts / "kldcap")
    return scripts / "kldcap"


def sources(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    shutil.copytree(
        qidentity.HERE, scripts / "kldcap", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copytree(qidentity.HERE.parent / "data", scripts / "data")
    monkeypatch.setattr(qidentity, "HERE", scripts / "kldcap")
    return scripts / "kldcap"


def edit(where, module, symbol):
    path = where / f"{module}.py"
    tree = ast.parse(path.read_text())
    names = symbol.split(".")
    node = next(n for n in tree.body if getattr(n, "name", None) == names[0])
    if len(names) == 2:
        node = next(n for n in node.body if getattr(n, "name", None) == names[1])
    node.body.insert(0, ast.parse('raise RuntimeError("capture mutation")').body[0])
    path.write_text(ast.unparse(tree))
