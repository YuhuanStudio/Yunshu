"""Keep public documentation aligned with the registered local API and settings."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from yunshu_engine import settings

ROOT = Path(__file__).resolve().parents[2]
READMES = [ROOT / f"README{suffix}.md" for suffix in ("", ".zh-TW", ".zh-CN")]
DOCS = (
    READMES
    + sorted((ROOT / "docs").glob("*.md"))
    + sorted((ROOT / "docs/guides").glob("*.md"))
)

# Each position is a translated heading, not merely the same heading count.
HEADINGS = [
    ("Yunshu 雲樞", "Yunshu 雲樞", "Yunshu 云枢"),
    ("Why Yunshu", "為什麼用雲樞", "为什么用云枢"),
    ("What it is", "這是什麼", "这是什么"),
    ("Install", "安裝", "安装"),
    ("What you can do", "可以做什麼", "可以做什么"),
    ("Talk", "對話", "对话"),
    ("Give work to an agent", "把工作交給代理", "把工作交给代理"),
    ("Make things", "做出東西", "做出东西"),
    ("Keep it together", "整理在一起", "整理到一起"),
    ("On your phone", "手機也能用", "手机也能用"),
    ("Connect your tools", "接上你的工具", "接上你的工具"),
    ("For your other apps", "給其他程式使用", "给其他程序使用"),
    ("How it is built", "怎麼組成", "结构"),
    ("Models", "模型", "模型"),
    ("Your data", "你的資料", "你的数据"),
    ("Where it is going", "接下來的方向", "接下来的方向"),
    ("Taking part", "參與", "参与"),
]


def readme_structure(text):
    """Heading identity/level and code language/section order, excluding fenced headings."""
    headings, blocks = [], []
    fence = None
    for line in text.splitlines():
        if line.startswith("```"):
            if fence is None:
                fence = line[3:]
                blocks.append((len(headings), fence))
            else:
                fence = None
        elif fence is None and (m := re.match(r"^(#{1,6}) (.+)$", line)):
            headings.append((len(m[1]), m[2]))
    assert fence is None, "unclosed code fence"
    return headings, blocks


def _examples(path):
    """The fenced blocks every language shares; a diagram's labels are translated, so only its arrows are compared."""
    blocks = re.findall(r"(?ms)^```[^\n]*\n.*?^```", path.read_text())
    return [
        re.sub(r'\["[^"]*"\]', "", b) if b.startswith("```mermaid") else b
        for b in blocks
    ]


def test_readme_translated_structure_matches():
    structures = [readme_structure(p.read_text()) for p in READMES]
    for lang, (headings, blocks) in enumerate(structures):
        assert [h for _, h in headings] == [h[lang] for h in HEADINGS]
        assert [level for level, _ in headings] == [
            level for level, _ in structures[0][0]
        ]
        assert blocks == structures[0][1], READMES[lang].name
        assert _examples(READMES[lang]) == _examples(READMES[0]), (
            f"{READMES[lang].name}: code example drift"
        )


def test_structure_detects_reordered_sections_and_missing_code():
    base = "## A\n```bash\necho ok\n```\n## B\n"
    assert readme_structure(base) != readme_structure(base.replace("## A", "## B", 1))
    assert readme_structure(base) != readme_structure("## A\n## B\n")


@pytest.mark.parametrize(
    "path",
    DOCS + sorted((ROOT / "frontend/docs").rglob("*.mdx")),
    ids=lambda p: str(p.relative_to(ROOT)),
)
def test_public_settings_are_registered(path):
    names = set(re.findall(r"\bYUNSHU_[A-Z][A-Z_0-9]+\b", path.read_text()))
    if path.name.startswith("upgrade"):
        retired = {
            "YUNSHU_ALLOW_AUTO_LOAD",
            "YUNSHU_AUXILIARY_SCHEDULING",
            "YUNSHU_DIFFUSION_SCHEDULER",
            "YUNSHU_SHARED_PREFIX",
        }
        assert not retired & settings.REGISTRY.keys()
        names -= retired
    assert not names - settings.REGISTRY.keys(), (
        path,
        names - settings.REGISTRY.keys(),
    )


@pytest.fixture(scope="module")
def routes():
    spec = importlib.util.spec_from_file_location(
        "doc_api_coverage", ROOT / "scripts/dev/api_coverage.py"
    )
    module = importlib.util.module_from_spec(spec)
    # dataclasses needs the module registered while executing it.
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return {r.split(" ", 1)[1] for r in module.implemented_routes()}


def endpoint_mentions(text):
    # Full local API prefixes only: relative Tavily paths are covered by its guide/tests.
    return set(
        re.findall(
            r"(?<![\w/])/(?:v1|api|tavily)/[\w/*{}:.-]+",
            re.sub(r"https?://[^\s)]+", "", text),
        )
    )


def route_matches(mention, routes):
    mention = re.sub(r"\{[^}]*\}", "{}", mention.rstrip("/.,"))
    # '*' is documentation shorthand for a registered route family.
    pattern = re.escape(mention).replace(r"\*", ".*")
    # Concrete example IDs must fit an existing parameterized route.
    if any(
        re.fullmatch(re.escape(r).replace(r"\{\}", "[^/]+"), mention) for r in routes
    ):
        return True
    return any(re.fullmatch(pattern, r) for r in routes)


@pytest.mark.parametrize("path", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_documented_endpoints_exist(path, routes):
    text = path.read_text()
    # The matrix explicitly preserves retired routes so users can migrate.
    if path.name == "API_SURFACE.md":
        text = re.sub(r"(?ms)^## Removed\n.*?(?=^## |\Z)", "", text)
    exceptions = {
        "API_SURFACE.md": {
            "/v1/fine_tuning": "not applicable",
            "/v1/moderations": "not applicable",
            "/v1/assistants": "not applicable",
            "/v1/vector_stores": "not applicable",
            "/v1/uploads": "not applicable",
            "/api/v1/gw/monitoring/prometheus": "Was",
        },
        # Answered by the console process (yunshu console), not by the engine's own app.
        "CONSOLE.md": {
            "/v1/yunshu/console": "console process",
            "/v1/yunshu/metrics/history": "console process",
        },
    }.get(path.name, {})
    mentions = endpoint_mentions(text)
    for endpoint, explanation in exceptions.items():
        assert endpoint in mentions and explanation in text
        assert not route_matches(endpoint, routes), (
            f"stale exclusion: {endpoint} is now served"
        )
    unknown = {
        p for p in mentions if not route_matches(p, routes) and p not in exceptions
    }
    assert not unknown, (str(path.relative_to(ROOT)), sorted(unknown))


def test_unknown_endpoint_is_rejected(routes):
    assert not route_matches("/v1/docs015_invented_endpoint", routes)
    assert route_matches("/v1/chat/completions/{completion_id}", routes)


FRONTEND_DOCS = sorted((ROOT / "frontend/docs").rglob("*.mdx"))

# The two enums Anthropic publishes for these result blocks:
# platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool and
# .../web-fetch-tool, "Errors" sections, fetched 2026-12-29.
SEARCH_ERROR_CODES = frozenset(
    {
        "too_many_requests",
        "invalid_tool_input",
        "max_uses_exceeded",
        "query_too_long",
        "request_too_large",
        "unavailable",
    }
)
FETCH_ERROR_CODES = SEARCH_ERROR_CODES | frozenset(
    {
        "url_too_long",
        "url_not_allowed",
        "url_not_in_prior_context",
        "url_not_accessible",
        "unsupported_content_type",
        "content_too_large",
    }
)
# A list item may carry a parenthetical gloss and one list separator, nothing else:
# a zh page writes "`query_too_long`（查詢超過 400 個字元）、`too_many_requests`".
_LIST_GAP = re.compile(
    r"^\s*(?:[（(][^）)]*[）)])?\s*"
    r"(?:,|，|、|：|:|和|與|与|或|and|or)\s*$"
)


def code_runs(segment):
    """Maximal runs of backticked names held together by list separators only."""
    runs, current, pos = [], [], None
    for found in re.finditer(r"`([a-z][a-z_]{2,})`", segment):
        if current and not _LIST_GAP.match(segment[pos : found.start()]):
            runs.append(current)
            current = []
        current.append(found[1])
        pos = found.end()
    if current:
        runs.append(current)
    return runs


def documented_error_codes(line, marker, official):
    """The error codes a line lists after naming one of the two result blocks.

    A run counts as a list of codes when it holds at least one the API publishes, so a
    page that only names a field (`error_code`) or a parameter is left alone.
    """
    segment = line.split(marker, 1)[1]
    # The other block's list, when the line names both, is not this block's.
    other = (
        "web_fetch_tool_result_error"
        if marker == "web_search_tool_result_error"
        else "web_search_tool_result_error"
    )
    if other in segment:
        segment = segment.split(other, 1)[0]
    return [code for run in code_runs(segment) if set(run) & official for code in run]


@pytest.mark.parametrize(
    "path", list(DOCS) + FRONTEND_DOCS, ids=lambda p: str(p.relative_to(ROOT))
)
def test_documented_server_tool_error_codes_are_official(path):
    # source-scan: a page's wording of the error codes is the thing under test. A code the
    # API does not publish cannot be one a client of this server ever sees.
    text = path.read_text()
    for marker, official in (
        ("web_search_tool_result_error", SEARCH_ERROR_CODES),
        ("web_fetch_tool_result_error", FETCH_ERROR_CODES),
    ):
        for lineno, line in enumerate(text.splitlines(), 1):
            if marker not in line:
                continue
            named = documented_error_codes(line, marker, official)
            unknown = sorted(set(named) - official)
            assert not unknown, (str(path.relative_to(ROOT)), lineno, marker, unknown)


def test_error_code_lists_are_read():
    # The scan above is only as good as this: a wrong code in a real list is caught, and a
    # field name on the same line is not mistaken for one.
    good = "`web_search_tool_result_error`: `invalid_tool_input`, `query_too_long`."
    assert documented_error_codes(
        good, "web_search_tool_result_error", SEARCH_ERROR_CODES
    ) == [
        "invalid_tool_input",
        "query_too_long",
    ]
    bad = "`web_search_tool_result_error`, `error_code` 為 `invalid_input`、`unavailable`。"
    assert "invalid_input" in documented_error_codes(
        bad, "web_search_tool_result_error", SEARCH_ERROR_CODES
    )
    fields = "`web_fetch_tool_result_error` 的 `error_code` 與 `allowed_domains`。"
    assert not documented_error_codes(
        fields, "web_fetch_tool_result_error", FETCH_ERROR_CODES
    )


@pytest.mark.parametrize("name", ["API_SURFACE.md", "API_EXTENSIONS.md"])
def test_memory_unit_contract_is_documented(name):
    # source-scan: the guide's wording of the unit contract is the thing under test
    from yunshu_engine.units import GIB

    path = ROOT / (
        "frontend/docs/api/extensions.mdx"
        if name == "API_EXTENSIONS.md"
        else "docs/guides/API_SURFACE.md"
    )
    text = path.read_text()
    assert GIB == 1024**3
    assert "1 GiB = 1024^3 bytes" in text
    assert "`*_bytes`" in text
    assert "128.0" in text


def test_corpus_reads_canonical_guide_content_once_instead_of_pointers(
    tmp_path, monkeypatch
):
    spec = importlib.util.spec_from_file_location(
        "quality_corpus_builder", ROOT / "scripts/data/build_quality_corpus.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "docs/guides").mkdir(parents=True)
    (tmp_path / "frontend/docs/guides").mkdir(parents=True)
    (tmp_path / "docs/guides/A.md").write_text("# A\n\nRead the current guide.\n")
    (tmp_path / "docs/guides/B.md").write_text("# B\n\nRead the current guide.\n")
    body = "Current guide content. " * 200
    (tmp_path / "frontend/docs/guides/a.mdx").write_text(body)
    (tmp_path / "docs/doc_sources.json").write_text(
        json.dumps(
            {
                "docs/guides/A.md": "frontend/docs/guides/a.mdx",
                "docs/guides/B.md": "frontend/docs/guides/a.mdx",
            }
        )
    )
    assert module.sources("prose", tmp_path / "unused") == [body]
