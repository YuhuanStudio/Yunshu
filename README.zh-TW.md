<div align="center">

# Yunshu

**為 Apple Silicon 打造的本機 LLM / VLM 推論伺服器，相容 OpenAI 與 Anthropic API。**

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml)

[English](README.md) · [简体中文](README.zh-CN.md) · **繁體中文**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/zh-TW/overview-dark.webp">
  <img src="docs/images/console/zh-TW/overview-light.webp" alt="Yunshu Console 總覽：即時請求狀態、tok/s 與前綴快取命中">
</picture>

</div>

Yunshu 透過 [MLX](https://github.com/ml-explore/mlx) 在你的 Mac 上執行語言與視覺模型。
它只提供一個 HTTP 端點，現有的 OpenAI 與 Anthropic 用戶端不必修改就能連上。
Yunshu 針對 Qwen3.8-27B、Qwen3.8-Flash-Next 與 Qwen4-35B-A3B 做過調校，其他 mlx-lm 與 mlx-vlm 模型也能執行。

## 功能特色

- 在支援的 Qwen 模型上使用推測解碼（MTP 頭或 DFlash2 草稿模型），解碼更快。
- 前綴快取同時放在記憶體與 SSD，長提示詞、後續回合與 agent 迴圈可以接續上次的進度，不必從頭算。
- 並行請求共用同一個解碼批次，不會互相排隊。
- 一個伺服器同時提供 OpenAI（Chat、Responses、Embeddings）、Anthropic Messages、Gemini、Ollama 與 LM Studio API。
- 支援工具呼叫、JSON schema、stop 字串、logprobs、推理輸出與取消請求。
- 用 `yunshu launch` 就能直接使用 Claude Code、Codex 與 opencode。
- 支援影像、音訊與影片輸入；語音轉文字、文字轉語音、OCR、圖像生成與 embeddings 可另外安裝擴充套件。
- 透過 WebSocket 或 WebRTC 的即時語音，以及用 MiniMax-H3 生成影片。
- 伺服器端的網路搜尋與抓取、程式碼執行與 MCP 工具，也可連接需要登入的遠端 MCP 伺服器（[`yunshu mcp add`](docs/guides/MCP.md)）。批次與評估排在互動請求之後執行。
- 網頁主控台：對話、生成圖片、影片與語音、讓程式代理在專案裡工作、群組討論、記筆記，背後有即時請求、模型、快取、日誌與 API 金鑰。
- 會管理記憶體：記憶體不足時請求會等待，或是附上原因直接拒絕，不會把 Mac 推進 swap。
- 預設保護隱私：不蒐集使用分析，診斷資訊也不會包含提示詞。

## 安裝

需要 macOS 15 以上的 Apple Silicon Mac、Python 3.13 與 [uv](https://docs.astral.sh/uv/)。
M5 等級的 Mac 需要 macOS 26.2 以上，才能使用 NAX 矩陣單元核心；在較舊的 macOS 上 Yunshu 仍可執行，只是不會用到它。

```bash runnable
uv tool install --python 3.13 "yunshu[vision]"      # or: brew install yuhuanstudio/tap/yunshu
yunshu doctor                                       # checks this Mac and says how to fix problems
```

這會安裝最新的穩定版。想試用 `main` 上的預先發行版，加上 `--prerelease allow`。更新用 `uv tool upgrade yunshu`（`brew upgrade yunshu`）；移除時，若安裝過服務先執行 `yunshu service uninstall`，再 `uv tool uninstall yunshu`（`brew uninstall yunshu`）。

## 快速開始

```bash runnable
yunshu pull mlx-community/Qwen3.5-9B-MLX-4bit
yunshu serve -m mlx-community/Qwen3.5-9B-MLX-4bit
```

伺服器會監聽 `http://127.0.0.1:8000`。不帶模型的 `yunshu serve` 會提供你下載過的所有模型，每個在第一次請求時載入。任何 OpenAI 用戶端都能直接使用：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")  # any key works
r = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Explain MLX in one sentence."}],
)
print(r.choices[0].message.content)
```

Anthropic SDK 的用法相同，只要把 `base_url` 設為 `"http://127.0.0.1:8000"`。curl、各 SDK 與 Open WebUI 的設定請看[用戶端](docs/guides/CLIENTS.md)。

要讓區網裡的其他裝置使用，請先建立 API 金鑰，再監聽本機以外的位址。`yunshu keys list` 與 `yunshu keys revoke` 用來管理金鑰；[其他機器能做的事](docs/guides/AUTH_AND_KEYS.md#what-other-machines-on-your-network-can-do)比你在這台 Mac 上能做的少。

```bash runnable
yunshu keys create laptop                 # the secret is shown once
yunshu serve -m mlx-community/Qwen3.5-9B-MLX-4bit --host 0.0.0.0
```

要讓 coding agent 使用本機模型：

```bash runnable
yunshu launch claude      # or: codex, opencode
```

各個 agent 的設定細節請看 [Agent 相容性](docs/guides/AGENT_COMPAT.md)。
模型選擇、儲存位置與升級，請看[首次執行](docs/guides/FIRST_RUN.md)。
想在登入時自動啟動伺服器，執行 `yunshu service install -m <model>`。

## 支援的模型

| 系列 | 範例檢查點 | 說明 |
|---|---|---|
| Qwen3.8-27B | `Jundot/Qwen3.8-27B-oQ4e-mtp` | 已調校。使用 MTP 頭做推測解碼；若已安裝 DFlash2 草稿模型則改用它。 |
| Qwen4-35B-A3B | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | 已調校。官方版本，磁碟佔用 35 GB，支援影像與 100 萬 token 的對話。 |
| Qwen3.8-Flash-Next | `Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp` | 已調校。磁碟佔用 77 GB，需要大記憶體的 Mac。`yunshu prepare` 可加快冷啟動。 |
| 其他 Qwen3.5 / 3.6 模型 | `mlx-community/Qwen3.5-9B-MLX-4bit` | 使用相同的引擎與快取；檢查點若有 MTP 頭，就支援推測解碼。 |
| GLM-5.3、DeepSeek-V4-Flash | | 大型模型。支援前綴快取，可選擇從 SSD 串流專家權重。 |
| Gemma 4、Qwen-VL、Qwen-Omni 與其他 mlx-vlm 模型 | | 模型支援時可輸入影像、音訊與影片。 |
| MiniCPM-o 5.5 | `openbmb/MiniCPM-o-5_5`，在這台 Mac 上轉檔 | 可用文字、圖片和錄音對話，能用中文和英文語音回答；目前還不能邊聽邊說。在原始碼目錄中用 `scripts/convert_minicpm_o.py` 和 `scripts/convert_minicpm_voice.py` 轉檔。 |
| MiniCPM5 與 MiniCPM-V | `mlx-community/MiniCPM-V-4.6-4bit` | 支援工具呼叫與思考；MiniCPM-V 4.6 和 4.7 還可輸入圖片和影片。 |
| Qwen-Image-2.1 | `Qwen/Qwen-Image-2.1` | 影像生成、參考圖編輯與 RGBA（`uv sync --extra imagegen`；Qwen Research License）。見 [docs/guides/IMAGE.md](docs/guides/IMAGE.md)。 |
| FLUX.2-klein-4B 與 SeedVR2-3B | `mflux-community/flux2-klein-4b-mflux-q4` | 影像生成與依指令修圖（FLUX.2 klein）、超解析度放大（SeedVR2）；需要 `uv sync --extra imagegen`。見 [docs/guides/IMAGE.md](docs/guides/IMAGE.md)。 |
| MiniMax-H3 | `MiniMaxAI/MiniMax-H3`（8-bit 套件） | `/v1/videos` 文生影片，**同步輸出立體聲音訊**（建立、輪詢、MP4；可選 4-8 步 Turbo LoRA）。MiniMax H3 社群授權：不適用於歐盟、英國、韓國、美國。見 [docs/guides/VIDEO.md](docs/guides/VIDEO.md)。 |
| mlx-lm 的純文字模型 | | 支援工具呼叫、JSON schema 與 logprobs。 |
| 語音轉文字：Whisper、Qwen3-ASR、Cohere Transcribe 2 與 Transcribe 2 Nano | `CohereLabs/cohere-transcribe-2.0-nano` | 透過 mlx-audio 提供 `/v1/audio/transcriptions`。長音訊分片執行，主模型在此期間持續解碼。Cohere Transcribe 2 支援 14 種語言，可自動偵測語言並回傳詞級時間戳。 |
| Fish Audio 語音（模型檔需自備） | `realtime1-mini-atd`、`drama-3`、`realtime1-mini-thinker`，在這台 Mac 上轉檔 | 判斷對方是否說完、可複製聲音的語音合成，以及聽得懂語音的對話模型。Fish Audio 社群授權：個人與研究用途免費，未經 Fish 授權不得作為託管服務。見 [docs/guides/TRANSPORTS.md](docs/guides/TRANSPORTS.md)。 |

<!-- 即時對話通過發佈檢查、指南寫好之後才取消註解；同時刪掉 MiniCPM-o 那一列的「目前還不能邊聽邊說」，並連到指南。
**即時對話（MiniCPM-o 5.5）。** 在 `/v1/realtime` 上邊聽邊說：可以開口打斷它，讓它看鏡頭或螢幕，講話的同時它還能呼叫工具。第一版的限制：支援中文和英文；沒有 WebRTC；不能用自己的聲音；沒有回音消除，請戴耳機。
-->

執行 `yunshu doctor -m <model>` 可以確認模型放不放得進記憶體。
各系列的支援狀況請看[模型支援](docs/guides/MODEL_SUPPORT.md)。

## 效能

Qwen4-35B-A3B oQ4e，0.1.8 版，測試機器為 128 GB 的 M5 Max。取 3 次執行的中位數，每個測試各用一個全新的伺服器。
「plain」列是 Yunshu 與 oMLX 都關閉推測解碼；Splash 1.7.7 使用預設設定，其中包含它的 DFlash2 草稿模型。
最後兩欄的數字為正，表示 Yunshu 較好。

| 項目 | Yunshu | oMLX | Splash | vs oMLX | vs Splash |
|---|---|---|---|---|---|
| code1k decode tok/s, plain (Splash: spec on) | 124.5 | 130.4 | 304.5 | -4.5% | -59.1% |
| code1k decode tok/s, MTP (Splash: spec on) | 186.3 | 190.0 | 304.5 | -2.0% | -38.8% |
| code, 8 concurrent requests tok/s, plain | 411.8 | 447.6 | 983.9 | -8.0% | -58.1% |
| cold TTFT 8k s | 1.77 | 1.67 | 1.65 | -6.2% | -7.4% |
| cold TTFT 128k s | 36.31 | 29.93 | 31.17 | -21.3% | -16.5% |
| warm TTFT 32k s | 0.174 | 0.602 | 0.034 | +71.1% | -412.0% |
| decode tok/s after 8k | 104.3 | 118.5 | 173.0 | -12.0% | -39.7% |
| decode tok/s after 128k | 95.3 | 93.8 | 150.4 | +1.5% | -36.7% |
| peak memory at 32K (GiB) | 40.4 | 36.8 | 24.8 | -9.9% | -63.2% |

Yunshu 在暖快取 TTFT 與 128K 提示詞之後的解碼速度領先 oMLX，其他大部分項目落後。
Splash 在解碼與記憶體上領先兩者。完整的 18 項表格與測試方法請看 [0.1.8 更新記錄](CHANGELOG.md)。
其他結果與重現方式請看[效能基準](docs/BENCHMARKS.md)。

## Console

`yunshu serve` 會同時在 8100 連接埠啟動網頁主控台，支援英文、繁體中文與簡體中文。

```bash runnable
yunshu serve -m <model>
```

那個終端機留給伺服器。請在另一個終端機打開主控台，或把網址貼到瀏覽器：

```bash
open http://127.0.0.1:8100/console/
```

打開就是對話。側欄可以到：

- **對話**：附引用來源的網頁搜尋、圖片與文件，用 `@` 指定工具、連接器、程式代理、筆記或檔案。
- **生成**：圖像、影片、語音、轉錄、辨識圖中文字，以及所有作品。
- **代理**：Claude Code、Codex、opencode、pi、Qwen Code、Gemini CLI、Goose、Kimi Code 或 Mistral Vibe 在你的資料夾裡工作，變更任何東西前先問你。代理要自己安裝。
- **專案、群組、筆記**：有自己指示的資料夾、一段對話裡的多個模型，以及可互相連結的筆記。
- **引擎**：即時請求、每秒 token 數、快取命中、模型、下載、日誌與 API 金鑰。引擎重新啟動時歷史紀錄照樣保留。

對話、作品與筆記都留在你的瀏覽器裡。見 [主控台指南](docs/CONSOLE.md)與 [Agent 指南](docs/guides/EMBEDDED_AGENT.md)。

## 文件

- [從 0.1.x 升級](frontend/docs/getting-started/upgrade.mdx)
- [首次執行](docs/guides/FIRST_RUN.md)、[命令列](docs/guides/CLI.md)、[用戶端](docs/guides/CLIENTS.md)、[疑難排解](docs/guides/TROUBLESHOOTING.md)
- [模型支援](docs/guides/MODEL_SUPPORT.md)、[推論功能](docs/guides/INFERENCE.md)、[多模態](docs/guides/MULTIMODAL.md)
- [API 涵蓋範圍](docs/guides/API_SURFACE.md)、[API 擴充](docs/guides/API_EXTENSIONS.md)、[API 參考](docs/API.md)
- [Agent 相容性](docs/guides/AGENT_COMPAT.md)、[網路搜尋](docs/guides/WEB_SEARCH.md)、[MCP](docs/guides/MCP.md)
- [設定](docs/CONFIGURATION.md)、[驗證與金鑰](docs/guides/AUTH_AND_KEYS.md)、[服務](docs/guides/SERVICE.md)
- [效能基準](docs/BENCHMARKS.md)、[路線圖](docs/ROADMAP.md)、[更新記錄](CHANGELOG.md)
- [所有文件與功能索引](docs/README.md)

## 參與貢獻

歡迎回報問題與提交 pull request。請先閱讀 [CONTRIBUTING](CONTRIBUTING.md)，資安問題的回報方式請看 [SECURITY](SECURITY.md)。

從原始碼執行：

```bash runnable
git clone https://github.com/YuhuanStudio/Yunshu.git && cd Yunshu
uv sync --extra vision
uv run yunshu serve -m <model>
```

## 授權與致謝

Yunshu 以 Apache 2.0 授權：[LICENSE](LICENSE)。
它建構在 [MLX](https://github.com/ml-explore/mlx)、[mlx-lm](https://github.com/ml-explore/mlx-lm)、[mlx-vlm](https://github.com/Blaizzy/mlx-vlm) 與 [mlx-audio](https://github.com/Blaizzy/mlx-audio) 之上。
取自其他專案的程式碼（例如 [oMLX](https://github.com/jundot/omlx)）保留原有聲明，記錄在 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)。
