"""Generate the three configuration pages and their repository compatibility pointer.

uv run python scripts/gen_config_docs.py          # write the file
uv run python scripts/gen_config_docs.py --check  # exit 1 if out of date
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_engine.settings import CATEGORIES, REGISTRY  # noqa: E402

OUT = ROOT / "docs" / "CONFIGURATION.md"

LANGS = ("en", "zh-TW", "zh-CN")

# The settings people change most, shown first. Every other one follows by area.
COMMON = (
    "YUNSHU_MODEL",
    "YUNSHU_MODELS_DIR",
    "YUNSHU_HOST",
    "YUNSHU_AUTH_TOKEN",
    "YUNSHU_CORS_ORIGINS",
    "YUNSHU_MODEL_TTL_SECONDS",
    "YUNSHU_MODEL_ALIASES",
    "YUNSHU_MAX_MEMORY_GB",
    "YUNSHU_APC_MEMORY_GB",
    "YUNSHU_APC_DISK_DIR",
    "YUNSHU_APC_DISK_GB",
    "YUNSHU_KV_PRECISION",
    "YUNSHU_DRAFT",
    "YUNSHU_DEFAULT_MAX_TOKENS",
    "YUNSHU_SAMPLING_DEFAULTS",
    "YUNSHU_WEB_SEARCH_PROVIDER",
    "YUNSHU_TAVILY_API_KEY",
    "YUNSHU_CODE_EXECUTION",
    "YUNSHU_PREVENT_SLEEP",
    "YUNSHU_AGENT_ROOTS",
)

INTRO = {
    "en": """Settings change how Yunshu behaves: which model it serves, who may connect and how much memory it uses. You can leave all of them alone to start.

## Change a setting

Save a value from the terminal, then restart the server:

```bash
yunshu config set default_max_tokens 2048
yunshu config
```

The second command shows each value and where it comes from. In the console, open Settings and then Effective settings to view and edit the same values. The console says whether a change applies now, on the next model load, or after a restart.

A name is `YUNSHU_` followed by words. In commands and files you may leave out `YUNSHU_` and use lower case.

## Which value wins

Yunshu uses the first value it finds, in this order:

1. Options of `yunshu serve`, including `--set KEY=VALUE`.
2. Environment variables.
3. The settings file: the one given with `--config` or `YUNSHU_CONFIG`, otherwise `~/.yunshu/config.toml`.
4. The default in the tables below.

A settings file is plain TOML. Table headers are optional and their names are ignored.

```toml
model = "~/models/Qwen3.5-9B-MLX-4bit"

[server]
default_max_tokens = 2048
```

On/off values accept `1`, `true`, `yes`, `on` and `0`, `false`, `no`, `off`. A value that cannot be read stops the server at startup and names the setting. An unknown `YUNSHU_` name is ignored with a warning that suggests the nearest one.""",
    "zh-TW": """設定決定 Yunshu 的行為：服務哪個模型、誰能連線、用多少記憶體。剛開始全部不用動。

## 修改設定

在終端機存一個值，然後重新啟動伺服器：

```bash
yunshu config set default_max_tokens 2048
yunshu config
```

第二個指令會列出每個值和它的來源。在主控台打開「設定」裡的「有效設定」，也能查看和修改同一批值。主控台會告訴你變更是即時生效、下次載入模型時生效，還是要重新啟動。

名稱是 `YUNSHU_` 加上幾個英文單字。在指令和設定檔裡可以省略 `YUNSHU_` 並用小寫。

## 哪個值優先

Yunshu 依下面的順序取第一個找到的值：

1. `yunshu serve` 的參數，包括 `--set KEY=VALUE`。
2. 環境變數。
3. 設定檔：`--config` 或 `YUNSHU_CONFIG` 指定的檔案，否則是 `~/.yunshu/config.toml`。
4. 下表的預設值。

設定檔是一般的 TOML。可以分區塊，區塊名稱會忽略。

```toml
model = "~/models/Qwen3.5-9B-MLX-4bit"

[server]
default_max_tokens = 2048
```

開關值接受 `1`、`true`、`yes`、`on` 與 `0`、`false`、`no`、`off`。讀不懂的值會讓伺服器啟動失敗並指出是哪一項。不認得的 `YUNSHU_` 名稱會忽略，並提示最接近的名稱。""",
    "zh-CN": """设置决定 Yunshu 的行为：服务哪个模型、谁能连接、用多少内存。刚开始全部不用动。

## 修改设置

在终端存一个值，然后重启服务器：

```bash
yunshu config set default_max_tokens 2048
yunshu config
```

第二个命令会列出每个值和它的来源。在控制台打开“设置”里的“生效设置”，也能查看和修改同一批值。控制台会告诉你更改是即时生效、下次加载模型时生效，还是需要重启。

名称是 `YUNSHU_` 加上几个英文单词。在命令和配置文件里可以省略 `YUNSHU_` 并用小写。

## 哪个值优先

Yunshu 按下面的顺序取第一个找到的值：

1. `yunshu serve` 的参数，包括 `--set KEY=VALUE`。
2. 环境变量。
3. 配置文件：`--config` 或 `YUNSHU_CONFIG` 指定的文件，否则是 `~/.yunshu/config.toml`。
4. 下表的默认值。

配置文件是普通的 TOML。可以分节，节名会忽略。

```toml
model = "~/models/Qwen3.5-9B-MLX-4bit"

[server]
default_max_tokens = 2048
```

开关值接受 `1`、`true`、`yes`、`on` 与 `0`、`false`、`no`、`off`。读不懂的值会让服务器启动失败并指出是哪一项。不认识的 `YUNSHU_` 名称会忽略，并提示最接近的名称。""",
}

TEXT = {
    "common": ("The settings people change most", "最常修改的設定", "最常修改的设置"),
    "all": ("All other settings", "其他所有設定", "其他所有设置"),
    "experimental": ("Experimental settings", "實驗性設定", "实验性设置"),
    "internal": ("Settings for debugging", "除錯用設定", "调试用设置"),
    "next": ("Next steps", "接下來", "接下来"),
    "head": (
        "| Setting | What it does |",
        "| 設定 | 作用 |",
        "| 设置 | 作用 |",
    ),
    "facts": (
        "Default: {default}. Takes: {values}. Applies {applies}.",
        "預設：{default}。可填：{values}。{applies}生效。",
        "默认：{default}。可填：{values}。{applies}生效。",
    ),
    "unset": ("unset", "未設定", "未设置"),
    "empty": ("empty", "空白", "空白"),
    "on": ("on", "開", "开"),
    "off": ("off", "關", "关"),
    "live": ("at once", "立即", "立即"),
    "reload": ("at the next model load", "下次載入模型時", "下次加载模型时"),
    "restart": ("after restart", "重新啟動後", "重启后"),
    "bool": ("on or off", "開或關", "开或关"),
    "int": ("whole number", "整數", "整数"),
    "float": ("number", "數字", "数字"),
    "gb": ("GiB or `disabled`", "GiB 或 `disabled`", "GiB 或 `disabled`"),
    "str": ("text", "文字", "文本"),
    "path": ("path", "路徑", "路径"),
    "list": ("comma list", "逗號清單", "逗号列表"),
    "json": ("JSON", "JSON", "JSON"),
}

CATEGORY_TITLES = {
    "model": ("Models", "模型", "模型"),
    "server": ("Server and requests", "伺服器與請求", "服务器与请求"),
    "auth": ("Who may connect", "誰可以連線", "谁可以连接"),
    "memory": ("Memory", "記憶體", "内存"),
    "cache": ("Disk cache space", "磁碟快取空間", "磁盘缓存空间"),
    "engine": (
        "Reading prompts and reusing them",
        "讀取提示詞與重複利用",
        "读取提示词与复用",
    ),
    "speculative": ("Guessing ahead for speed", "猜字加速", "猜字加速"),
    "text-engine": (
        "Output rules and model precision",
        "輸出格式與模型精度",
        "输出格式与模型精度",
    ),
    "kernels": ("GPU programs", "GPU 程式", "GPU 程序"),
    "voice": ("Live voice", "即時語音", "实时语音"),
    "image-video": ("Pictures", "圖片生成", "图片生成"),
    "embeddings": ("Helper models", "輔助模型", "辅助模型"),
    "mcp": ("MCP tool servers", "MCP 工具伺服器", "MCP 工具服务器"),
    "server-tools": (
        "Web search, web pages and code",
        "網路搜尋、網頁與程式執行",
        "网页搜索、网页与代码运行",
    ),
    "observability": ("Logs and diagnostics", "紀錄與診斷", "日志与诊断"),
    "console": ("Web console", "網頁主控台", "网页控制台"),
    "cli": ("Command line", "命令列", "命令行"),
}

NEXT = {
    "en": "- [CLI reference](/docs/guides/cli)\n- [Quickstart](/docs/getting-started/quickstart)\n- [Troubleshooting](/docs/guides/troubleshooting)",
    "zh-TW": "- [CLI 指令參考](/docs/guides/cli)\n- [快速開始](/docs/getting-started/quickstart)\n- [疑難排解](/docs/guides/troubleshooting)",
    "zh-CN": "- [CLI 命令参考](/docs/guides/cli)\n- [快速开始](/docs/getting-started/quickstart)\n- [故障排除](/docs/guides/troubleshooting)",
}


def _translations(lang: str) -> dict[str, str]:
    """The console's descriptions in ``lang``, which the Chinese pages use too."""
    path = ROOT / f"frontend/src/i18n/locales/{lang}/settingdesc.ts"
    found = re.findall(
        r"""^  (YUNSHU_[A-Z0-9_]+):\s*("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'),""",
        path.read_text(),
        flags=re.M,
    )
    return {name: ast.literal_eval(value) for name, value in found}


def _default(s, i: int) -> str:
    if (
        s.default is None
        or s.default == ()
        or (s.default == "" and not s.empty_is_value)
    ):
        return TEXT["unset"][i]
    if s.default == "":
        return TEXT["empty"][i]
    if isinstance(s.default, bool):
        return TEXT["on" if s.default else "off"][i]
    if (
        isinstance(s.default, int)
        and s.default >= 1024 * 1024
        and s.default % (1024 * 1024) == 0
    ):
        return f"{s.default} ({s.default // (1024 * 1024)} MiB)"
    if isinstance(s.default, tuple):
        return f"`{','.join(s.default)}`"
    return f"`{s.default}`"


def _values(s, i: int) -> str:
    if s.type == "enum":
        return " ".join(f"`{c}`" if c else TEXT["empty"][i] for c in s.choices)
    return TEXT[s.type][i]


BREAK = "<br />"  # the one tag a cell holds; gen_docs_config.py lets it through


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _table(rows, i: int, words: dict[str, str]) -> list[str]:
    out = [TEXT["head"][i], "|---|---|"]
    for s in rows:
        says = s.description if i == 0 else words[s.name]
        facts = TEXT["facts"][i].format(
            default=_default(s, i), values=_values(s, i), applies=TEXT[s.applies][i]
        )
        out.append(f"| `{s.name}` | {_cell(says)}{BREAK}{_cell(facts)} |")
    out.append("")
    return out


def render(lang: str = "en") -> str:
    """The page body in ``lang``, without the front matter."""
    i = LANGS.index(lang)
    words = {} if i == 0 else _translations(lang)
    out = [INTRO[lang], "", f"## {TEXT['common'][i]}", ""]
    out += _table([REGISTRY[n] for n in COMMON], i, words)
    out += [f"## {TEXT['all'][i]}", ""]
    for cat in CATEGORIES:
        rows = [
            s
            for s in REGISTRY.values()
            if s.category == cat and s.stability == "stable" and s.name not in COMMON
        ]
        if rows:
            out += [f"### {CATEGORY_TITLES[cat][i]}", ""]
            out += _table(rows, i, words)
    for stability in ("experimental", "internal"):
        rows = [s for s in REGISTRY.values() if s.stability == stability]
        if rows:
            out += [f"## {TEXT[stability][i]}", ""]
            out += _table(rows, i, words)
    out += [f"## {TEXT['next'][i]}", "", NEXT[lang]]
    return "\n".join(out) + "\n"


def pointer() -> str:
    return "# Configuration\n\nRead the [configuration guide](../frontend/docs/guides/configuration.mdx) for settings, defaults and precedence.\n"


def configuration_pages(*, check: bool) -> int:
    spec = importlib.util.spec_from_file_location(
        "frontend_gen_docs_config", ROOT / "frontend/scripts/gen_docs_config.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main(check=check)


def main() -> int:
    text = pointer()
    check = "--check" in sys.argv
    if check:
        if not OUT.exists() or OUT.read_text() != text:
            print(
                f"{OUT.relative_to(ROOT)} is out of date; run scripts/gen_config_docs.py"
            )
            return 1
        return configuration_pages(check=True)
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return configuration_pages(check=False)


if __name__ == "__main__":
    raise SystemExit(main())
