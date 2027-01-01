<div align="center">

# Yunshu 雲樞

**一台 Mac，一整個 AI 工作台。**

開口和它聊天，讓代理改你的專案，畫一張圖，把想法記下來。
這些事可以同時進行，模型全部跑在你自己的電腦上。

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml)

[安裝](#安裝) · [可以做什麼](#可以做什麼) · [給其他程式使用](#給其他程式使用) · [文件](docs/README.md)

[English](README.md) · [简体中文](README.zh-CN.md) · **繁體中文**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-TW/chat-dark.webp">
  <img src="docs/images/readme/zh-TW/chat-light.webp" alt="對話頁：查資料、附上來源的回答">
</picture>

</div>

## 為什麼用雲樞

- **真的能聊天。** 它邊聽邊說，你可以插話、給它看鏡頭或畫面，還能一邊聊一邊交代工作。
- **一台 Mac 同時做很多事。** 代理在改程式、背景在畫圖，你正在等的回答仍然優先。放不下的模型會說明原因，不會拖垮整台電腦。
- **越用越省時間。** 長對話和代理的工作會接著上次算過的地方做，不必從頭來。
- **東西是你的。** 不用帳號，不做使用追蹤。家裡的手機和其他電腦也能連進來用。

## 這是什麼

雲樞把你用 AI 做的事集中在一個地方，而且在你自己擁有的電腦上。

安裝後用瀏覽器打開。每一種工作都有自己的房間：對話、專案、代理、生成工作室、筆記和模型群組。它們共用同一批模型，所以工作室做的圖可以放進對話，回答可以存成筆記，或交給代理去做。

底下是自己開發、專為 Apple Silicon 打造的推論引擎。不用工作台也能單獨使用它：它支援你其他程式本來就在用的 API。

## 安裝

需要 Apple Silicon 的 Mac、macOS 15 以上，以及 [uv](https://docs.astral.sh/uv/)。M5 系列要 macOS 26.2 以上才有 NAX kernel。

```bash runnable
uv tool install --python 3.13 "yunshu[vision]"     # or: brew install yuhuanstudio/tap/yunshu
yunshu pull mlx-community/Qwen3.5-9B-MLX-4bit
yunshu serve
```

打開 <http://127.0.0.1:8100/console/>，送出第一則訊息，或先按**載入**。上面的模型適合 16 GB 以上的 Mac。`yunshu doctor` 檢查你的 Mac，`yunshu doctor -m <model>` 說明某個模型放不放得下。

語音、有聲影片和聲音功能要多裝一個部分：改裝 `"yunshu[vision,audio]"`；需要 embeddings 就再加上 `embeddings`。Homebrew 裝的是對話和看圖需要的部分。[所有部分](frontend/docs/getting-started/install.zh-TW.mdx)

從 0.1.x 升級？請先看[有哪些改變](frontend/docs/getting-started/upgrade.zh-TW.mdx)：這是一個新的應用程式，舊主控台存在瀏覽器裡的對話不會搬過來。

## 可以做什麼

### 對話

附上圖片、文件、錄音和影片提問（模型支援時）。搜尋網頁並看到來源。打 `@` 指定這則訊息要用什麼：工具、連接的服務、筆記、檔案或代理。可以編輯、分支，也能讓兩個模型並排比較。

回答可以邊寫邊念出來。

**開口交談。** 不用按按鈕的對話：它邊說邊聽，你可以插話，讓它看鏡頭或畫面，工具在忙時它也繼續聊。可以用一個能聽、能看、能說的模型，也可以自己挑三個：一個負責聽、一個負責想、一個負責說。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-TW/live-dark.webp">
  <img src="docs/images/readme/zh-TW/live-light.webp" alt="即時對話：邊聽邊說，字幕同步，還能交代工作">
</picture>

### 把工作交給代理

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-TW/agent-dark.webp">
  <img src="docs/images/readme/zh-TW/agent-light.webp" alt="代理要改檔案前，先給你看改了什麼">
</picture>

Claude Code、Codex、opencode 等代理，用在你 Mac 上執行的模型，從你的資料夾開始工作。每一步、每處變更你都看得到，寫入或執行前會先問你。代理要自己安裝（[指南](frontend/docs/guides/console-agent.zh-TW.mdx)）。

### 做出東西

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-TW/studio-dark.webp">
  <img src="docs/images/readme/zh-TW/studio-light.webp" alt="工作室：用文字生成的圖片">
</picture>

用文字生成圖片、修改圖片、生成帶聲音的影片、語音、轉錄，以及讀出照片裡的文字。你做過的東西都收在同一個地方（[圖片](frontend/docs/guides/pictures.zh-TW.mdx)、[影片](docs/guides/VIDEO.md)）。

圖片功能要多兩步：安裝 `imagegen` 額外套件，再執行 `yunshu install imagegen`（[做法](frontend/docs/guides/pictures.zh-TW.mdx)）。

### 整理在一起

<table>
<tr>
<td width="50%">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-TW/groups-dark.webp">
<img src="docs/images/readme/zh-TW/groups-light.webp" alt="群組：幾個模型各有角色，一起討論">
</picture>
</td>
<td width="50%">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-TW/notes-dark.webp">
<img src="docs/images/readme/zh-TW/notes-light.webp" alt="筆記關係圖">
</picture>
</td>
</tr>
</table>

專案收著資料夾、指示和相關對話。筆記彼此連結。群組讓幾個模型坐在同一桌，各有角色，由你決定誰回答。

### 手機也能用

手機和家裡其他電腦用瀏覽器就能連進來，也能用麥克風和鏡頭（[做法](frontend/docs/guides/https.zh-TW.mdx)）。

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-TW/phone-chat-dark.webp">
    <img src="docs/images/readme/zh-TW/phone-chat-light.webp" alt="手機上的對話" width="38%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-TW/phone-engine-dark.webp">
    <img src="docs/images/readme/zh-TW/phone-engine-light.webp" alt="手機上的引擎總覽" width="38%">
  </picture>
</p>

### 接上你的工具

加入本機或網路上的 MCP 伺服器，需要登入的也可以，並決定哪些工具不必詢問就能執行。對話和 API 請求會使用它們；代理另外可以請你的 Mac 畫圖或說話。

## 給其他程式使用

引擎在 `http://127.0.0.1:8000` 回應。為 OpenAI、Anthropic、Gemini、Ollama 或 LM Studio 寫的程式不必修改就能用。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
r = client.chat.completions.create(model="mlx-community/Qwen3.5-9B-MLX-4bit", messages=[{"role": "user", "content": "Hello"}])
```

```bash runnable
yunshu launch claude      # or: codex, opencode
```

文字、視覺、工具呼叫、JSON schema、embeddings、語音輸入與輸出、即時語音、圖片和影片：見 [API 指南](frontend/docs/api/overview.zh-TW.mdx)。家裡其他電腦也能用：先建立一把[金鑰](frontend/docs/guides/auth-and-keys.zh-TW.mdx)，再用 `--host 0.0.0.0` 啟動。

## 怎麼組成

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-TW/architecture-dark.webp">
  <img src="docs/images/readme/zh-TW/architecture-light.webp" alt="瀏覽器連到 8100 連接埠的工作台，你的程式連到 8000 連接埠的引擎，兩者都在你的 Mac 上">
</picture>

你的 Mac 上跑兩個行程：工作台（8100 連接埠），以及內含服務的引擎（8000 連接埠）。引擎重新啟動時工作台照常運作。引擎可以在沒有螢幕的 Mac 上單獨執行，工作台也能使用另一台 Mac 的引擎。

引擎做的這些事，你會感覺得到：

- **不必從頭算。** 長對話和代理的工作，從記憶體與硬碟上的快取接著做。
- **同時做好幾件事。** 你正在等的請求，排在批次工作和你標成「可以等」的工作前面。
- **不會把 Mac 撐爆。** 放不下的模型會附原因拒絕，不讓系統開始用硬碟當記憶體，整台變慢。
- **先猜再驗。** 在支援的模型上，一步就能確認好幾個詞。

和其他引擎的速度比較（附方法與日期，也包括我們比較慢的部分）：[效能實測](frontend/docs/guides/benchmarks.zh-TW.mdx)。

## 模型

| 想做什麼 | 模型 | 下載大小 | Mac 記憶體 | 授權 |
|---|---|---|---|---|
| 對話、文件與圖片 | `mlx-community/Qwen3.5-9B-MLX-4bit` | 6 GB | 16 GB | Apache-2.0 |
| 更強的對話與代理 | `Jundot/Qwen3.8-27B-oQ4e-mtp` | 16 GB | 32 GB | Apache-2.0 |
| 長時間的代理工作 | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | 35 GB | 64 GB | Apache-2.0 |
| 我們調校過最大的模型 | `Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp` | 77 GB | 128 GB | Qwen 社群授權 |
| 能聽、能看、能說（[在你的 Mac 上轉換](frontend/docs/guides/minicpm-o.zh-TW.mdx)） | `openbmb/MiniCPM-o-5_5` | 73 GB | 64 GB | Apache-2.0 |
| 生成圖片 | `filipstrand/Z-Image-Turbo-mflux-4bit` | 5.5 GB | 16 GB | Apache-2.0 |
| 生成帶聲音的影片 | `appautomaton/minimax-h3-base-8bit-mlx` | 74 GB | 見[指南](docs/guides/VIDEO.md) | MiniMax H3：歐盟、英國、南韓、美國不可使用 |
| 把語音寫成文字 | `mlx-community/whisper-large-v3-mlx` | 3 GB | 16 GB | MIT |

記憶體欄是雲樞自己的估計（`yunshu doctor -m`）；這些模型是在 128 GB 的 Mac 上測試的。

每個模型哪些功能可用：[模型支援](frontend/docs/guides/model-support.zh-TW.mdx)。

## 你的資料

模型在你的 Mac 上執行。不需要帳號、不做使用追蹤，診斷資訊也不含你寫的內容。只有用到會送出資料的功能時，才有東西離開這台電腦：下載模型、網頁搜尋、遠端工具、代理自己的服務、檢查更新。另外，主控台的模型頁會用公開的模型名稱向 Hugging Face 查詢資料，設定 `YUNSHU_HUB_LOOKUP=0` 就不查。

目前你在瀏覽器裡產生的對話、筆記和作品，就存在那個瀏覽器裡：請固定用同一個瀏覽器，重要的內容記得匯出。

## 接下來的方向

資料改由雲樞自己保存，不再放在瀏覽器裡；家裡每個人有自己的空間；雲端模型和你 Mac 上的模型並用；以及桌面應用程式。[路線圖](frontend/docs/developers/roadmap.zh-TW.mdx)

## 參與

歡迎回報問題和送出 pull request。請先看 [CONTRIBUTING](CONTRIBUTING.md)，安全問題請依 [SECURITY](SECURITY.md) 回報。變更紀錄在 [Changelog](CHANGELOG.md)。

從原始碼執行：

```bash runnable
git clone https://github.com/YuhuanStudio/Yunshu.git && cd Yunshu
uv sync --extra vision --extra audio
uv run yunshu serve -m <model>
```

雲樞以 Apache 2.0 授權：[LICENSE](LICENSE)。建構於 [MLX](https://github.com/ml-explore/mlx)、[mlx-lm](https://github.com/ml-explore/mlx-lm)、[mlx-vlm](https://github.com/Blaizzy/mlx-vlm) 和 [mlx-audio](https://github.com/Blaizzy/mlx-audio)。取自其他專案（例如 [oMLX](https://github.com/jundot/omlx)）的程式碼，聲明保留在 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)。
