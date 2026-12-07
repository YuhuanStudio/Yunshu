<div align="center">

# Yunshu

**為 Apple Silicon 打造的家用 AI 工作台。**

Mac 上的一個本地進程，透過 MLX 在裝置端執行：對話與視覺模型、語音、embeddings 與圖像，
經由 OpenAI、Anthropic、Gemini、Ollama、MCP 與 Realtime API 提供，另有本地網頁 console。
為低延遲而設計：首字快、推測解碼，並重用已經算過的前綴。每個請求都走同一條服務路徑，也就是 round driver，
因此並行請求共用一個 decode 批次，不必排隊。**Qwen3.8-27B**、**Qwen3.8-Flash-Next** 與官方
**Qwen4-35B-A3B** 是第一梯隊的調校模型；優先在 128 GB 的 M5 Max 上開發與量測。

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml)

[English](README.md) · [简体中文](README.zh-CN.md) · **繁體中文**

</div>

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/zh-TW/overview-dark.webp">
  <img src="docs/images/console/zh-TW/overview-light.webp" alt="Yunshu console 總覽：即時請求階段、tok/s、前綴快取命中">
</picture>


## 亮點

- **單一服務路徑。** 每個模型，無論視覺或純文字，都是 round driver 上的一組 row：每個請求先在自己的快取上 prefill，
  再加入共用的 decode 批次，具備逐 row 取樣、前綴快取、推測解碼與媒體輸入。各模型家族的程式碼放在宣告式的架構套件中，
  由共用區塊組成，[ARCHITECTURES](docs/ARCHITECTURES.md) 即由這些宣告生成。[Round driver 說明](docs/guides/ROUND_DRIVER.md)。
- **Qwen4-35B-A3B，第一級支援。** 官方 `qwen4_moe` checkpoint 從發布當天就能服務，包含 1M token 的對話；
  [0.1.8 變更紀錄](CHANGELOG.md)在同一台機器上與 oMLX、Splash 比較，並列出雲樞仍落後的格子。
- **推測解碼由使用者選擇。** MTP 頭、DFlash2 草稿模型或關閉（`YUNSHU_DRAFT`）；`yunshu tune spec` 會在你的模型與 prompt 上
  量測各選項，並可儲存最快的一個。並行的 row 也能草稿。在不增加成本的地方，驗證 kernel 具備列不變性。
- **品質門檻，而非逐位元相同。** 當 `yunshu-verify quality` 通過時，變更才會發布：逐 token 的 KLD、regret 與 top-1，
  對照 fp32 參考，並在每條服務路徑上與基準配對比較。有損選項（KV 精度、權重量化）是明確的設定，預設為無損。
  [驗證](docs/guides/VERIFICATION.md)。
- **混合與視窗模型的前綴快取。** 為 attention + GatedDeltaNet 模型，以及視窗／壓縮快取（Gemma 4、DeepSeek-V4）
  保存精確 checkpoint，放在 RAM 與 SSD，重開後仍在；可再加儲存層。後續輪次從上一則回覆的快取續跑。
- **快速路徑上的完整 API。** 工具呼叫、JSON schema、停止序列、logprobs、推理、取消，涵蓋 OpenAI Chat / Responses、
  Anthropic Messages、Gemini 與 Ollama；MCP 與 Realtime 在同一個伺服器上。
- **記憶體有帳可查。** 主機沒有餘裕容納請求的 KV 與 prefill 工作區時，請求會等待；放不下的模型或 prompt 會附上原因直接拒絕，
  而不是進入 swap。MoE expert 串流把大型模型的一部分留在 SSD。
- **型別化決策**：`/v1/decisions` 用決策 checkpoint 一次前向傳遞回答是非、選擇與分級問題，
  附校準過的機率，不生成文字。
- **原生支援程式碼 agent**：Claude Code、Codex、opencode 透過各自的 API 運作，含伺服器端網頁
  搜尋／抓取與 MCP。
- **本地且私密**：不傳送使用統計；診斷資料不含 prompt。
- **完整的 console**：本地網頁 console，有即時請求階段（排隊、含快取命中區段的 prefill、decode）、請求歷史、
  日誌、模型（每個已載入的模型一張卡）、快取、推理測試、含每把金鑰配額的 API 金鑰、設定（含 CORS 編輯器）、驗證（`#/qa`）頁面與主機功耗／時脈／溫度，
  另有浮動的狀態島。[Console 說明](docs/CONSOLE.md)。
- **帶引用的網頁搜尋**、**Evals 與已儲存的 completions**、**主機遙測**與**多把 API 金鑰**：見
  [網頁搜尋](docs/guides/WEB_SEARCH.md)、[Evals](docs/guides/EVALS.md)、[遙測](docs/guides/TELEMETRY.md)與
  [金鑰](docs/guides/AUTH_AND_KEYS.md)說明。
- **MoE expert 串流**：把 MoE 模型的一部分 routed experts 留在磁碟上，需要時再讀入，以速度換取常駐記憶體（免設定的常駐配置）。[說明](docs/guides/EXPERT_STREAMING.md)。

## 能力總覽

Yunshu 提供的所有能力，分組列出。每一列連到有範例與限制的說明；部分支援或實驗中的項目都會標明。同一份清單也以機器可讀形式放在 [`docs/feature_index.json`](docs/feature_index.json)。

**推論**

| 能力 | 內容 |
|---|---|
| [推測解碼](docs/guides/INFERENCE.md) | DFlash2、MTP 與 prompt-copy 草稿，搭配 row-invariant 的驗證 kernel；草稿方式由使用者設定（`YUNSHU_DRAFT`、`yunshu tune spec`）；貪婪輸出在發版驗證 cell 上與關閉推測時相同 |
| [文字模型推測](docs/guides/INFERENCE.md) | n-gram / suffix 草稿，用於 mlx-lm 模型與 round driver 的通用層，逐請求（`spec_decode`）或預設（`YUNSHU_NGRAM_DEFAULT`）啟用；Gemma 4 assistant 與 draft LM 草稿需明確開啟（`YUNSHU_GEMMA4_ASSISTANT`、`YUNSHU_DRAFT_MODEL`） |
| [通用層推測](docs/guides/ROUND_DRIVER.md) | 通用層解碼視窗的列不變 kernel（`hc_rows`、`window_rows`、`window_ssm`）：視窗的 logits 在已測模型上與單 token 解碼逐位元相同（DeepSeek-V4-Flash 程式碼、Gemma 4 E2B、Qwen2.5-7B，以及小型隨機權重 Nemotron-H 類模型）；GLM-5.3 MTP 頭與 DeepSeek-V4 DSpark 頭需 `YUNSHU_GENERIC_HEAD` 明確開啟（實驗性） |
| [前綴快取（APC）](docs/guides/KV_CACHE_MATRIX.md) | 混合模型的精確 checkpoint，位於 RAM、SSD 與可選儲存層；圖片與音訊鍵 |
| [結構化輸出](docs/guides/INFERENCE.md) | JSON schema、regex、選項與文法在解碼時強制，含工具參數 |
| [有損記憶體選項](docs/guides/INFERENCE.md) | KV 精度（`YUNSHU_KV_PRECISION`：int8 適用各層，auto / q2 / q3 / q4 適用文字 checkpoint）、壓縮 WARM 層與載入時量化；預設關閉 |
| [大型 MoE 載入（部分）](docs/guides/INFERENCE.md) | 社群 DeepSeek-V4-Flash 權重包的位元與 group size 由張量形狀推得；載入前有容納檢查 |
| [MoE 專家串流（實驗性）](docs/guides/EXPERT_STREAMING.md) | 每個 MoE 層只常駐部分路由專家，其餘依需要從 checkpoint 讀取；可選的有損冷專家裁剪，預設關閉 |
| [YaRN 長上下文](docs/guides/YARN.md) | `YUNSHU_YARN_FACTOR` 在載入時擴展 Qwen3.5 系列 checkpoint 的 rope 範圍；品質選項，預設關閉 |
| [記憶體准入](docs/guides/ROUND_DRIVER.md) | 主機沒有餘裕容納請求的 KV 與 prefill 工作區時，請求在佇列等待；壓力下前綴快取退到 SSD；每個請求回報被擋的原因；閒置時每個引擎歸還只為下一個請求保留的記憶體（`GET /v1/yunshu/memory` 的 `idle`）；非 LLM 請求在執行中工作後面被擋 120 秒會以 `503 memory_busy` 加 `Retry-After` 拒絕，判定次數計入 `admission` |
| [Neural Engine FFN 分擔（實驗、有損）](docs/guides/ANE_FFN_SPLIT.md) | 選用：27B prefill 時，把每層稠密 FFN 的 W8A8 一部分交給 Apple Neural Engine 與 GPU 並行（Splash 方案）；量測見該說明 |
| [Round driver](docs/guides/ROUND_DRIVER.md) | 每個 mlx-vlm 模型都由這裡服務；Qwen3.5 系列（稠密與 MoE）與 Qwen3.8-Flash-Next 的多列推測解碼：並行請求也會做草稿（MTP 鏈、DFlash2 樹；複製鏈僅限稠密與 MoE Qwen3.5，Flash-Next 沒有複製草稿器；MoE 在真實 checkpoint 上的一致性尚未實測），推測開啟與關閉輸出相同 |
| [模型家族上線](docs/guides/MODEL_BRINGUP.md) | 在 round driver 與 arch 套件上加入新家族的步驟：別名、manifest、快取、工具格式、草稿器、記憶體與驗收清單 |
| [模型支援](docs/guides/MODEL_SUPPORT.md) | 各系列哪些是調校、通用與已驗證；沒有引擎能服務的 checkpoint（擴散語言模型、平面佈局的圖像 checkpoint）在載入時就被拒絕並說明原因 |
| [後續輪次](docs/guides/INFERENCE.md) | 後續輪次從上一則回覆的 decode 快取接續（`YUNSHU_NEXT_TURN_PREFILL=decode`，預設；數值可能與冷重新預填不同）；`exact` 為逐位元相同的重新預填；`stride` 把回覆預填成 APC checkpoint |
| [多列推測](docs/guides/ROUND_DRIVER.md) | 每個請求都是 round driver 的一個 row；Qwen3.5 系列與 Flash-Next 的並行 row 也會一起起草（MTP 鏈、共用驗證預算的 DFlash2 草稿） |
| [孤兒請求接手](docs/guides/INFERENCE.md) | 客戶端逾時斷線的生成會保留 120 秒；相同的重送請求（串流或非串流）直接接手，不重算 |

**API**

| 能力 | 內容 |
|---|---|
| [OpenAI API](docs/guides/API_SURFACE.md) | Chat、Completions、Responses（HTTP 與 WebSocket）、Embeddings、Models、Files、Batches、Conversations |
| [Anthropic API](docs/guides/API_SURFACE.md) | Messages、count_tokens、batches、thinking、工具、cache_control、文件與引用 |
| [Ollama API](docs/guides/API_SURFACE.md) | /api/chat、/api/generate 與原生模型管理（pull、copy、delete、show） |
| [Gemini API](docs/guides/GEMINI_OLLAMA.md) | generateContent、streamGenerateContent（SSE）、countTokens、models；可用 `google-genai` SDK |
| [Responses 延伸](docs/guides/API_SURFACE.md) | 用戶端執行的 computer 工具、conversations、壓縮、previous_response_id（記憶體內儲存由 `YUNSHU_RESPONSES_STORE_MAX_BYTES` 設上限） |
| [已儲存的 chat completions](docs/guides/API_SURFACE.md) | store: true 後可列出、取得、更新、刪除並列出訊息 |
| [Evals](docs/guides/EVALS.md) | OpenAI Evals API，含字串比對、相似度與本機模型評分器 |
| [型別化決策](docs/guides/DECISIONS.md) | 一次前向傳遞給出是非、選擇與分數答案及機率，不生成文字 |
| [Batches、Files 與 tokenizer](docs/guides/API_SURFACE.md) | OpenAI 與 Anthropic batches、Files API、tokenize / detokenize / apply-template / props |
| [傳輸方式](docs/guides/TRANSPORTS.md) | SSE、WebSocket 串流、Unix socket、HTTP/2、可選 WebRTC |
| [Yunshu 延伸](docs/guides/API_EXTENSIONS.md) | 請求 id、即時階段、prefill 進度、取消、期限、x_yunshu 統計、warmup、記憶體單位 |
| [Prompt caching API](docs/guides/PROMPT_CACHING_APIS.md) | 三種方言的 cache_control 與快取 token 計數 |

**Agent 與工具**

| 能力 | 內容 |
|---|---|
| [程式碼 agent](docs/guides/AGENT_COMPAT.md) | Claude Code、Codex、opencode 透過各自的 API 運作；`yunshu launch` |
| [網頁搜尋與擷取](docs/guides/WEB_SEARCH.md) | 伺服器端 web_search / web_fetch 與引用；DuckDuckGo、Wikipedia、SearXNG、Tavily、Serper、Perplexity |
| [程式碼執行](docs/guides/CODE_EXECUTION.md) | Anthropic code_execution（bash、文字編輯器、Python REPL、程式化工具呼叫）、OpenAI code_interpreter、shell 與 /v1/containers 在本機的 sandbox-runtime 內執行；需手動開啟，預設無網路 |
| [Tavily 相容 API](docs/guides/TAVILY.md) | search、extract、crawl、map、research 與 MCP，含 provider 健康退避 |
| [MCP](docs/guides/MCP.md) | 原生 MCP 端點，以及請求中指定的遠端 MCP server |
| [用戶端設定](docs/guides/CLIENTS.md) | curl、OpenAI 與 Anthropic SDK、Open WebUI |
| [經驗證的輔助請求排程](docs/guides/AUXILIARY_SCHEDULING.md) | 已擷取的 opencode 標題請求讓位給互動回合；未知請求維持一般優先序 |

**多模態**

| 能力 | 內容 |
|---|---|
| [圖片、音訊與影片輸入](docs/guides/MULTIMODAL.md) | mlx-vlm 模型在 Chat、Responses、Messages 接受媒體；媒體進入快取鍵 |
| [語音對語音（部分）](docs/guides/MULTIMODAL.md) | Qwen3-Omni 原生語音；圖片與音訊 APC 有配對驗證，圖片加音訊混合重用尚未驗證 |
| [Realtime 語音](docs/guides/MULTIMODAL.md) | WebSocket 與可選 WebRTC、伺服器 VAD、打斷、短期 client secret、本機聲音 |
| [語音轉文字與文字轉語音](docs/guides/MULTIMODAL.md) | transcriptions、translations、speech 與 voices |
| [OCR 與圖像生成](docs/guides/MULTIMODAL.md) | GLM-OCR 文字擷取，跑在 VLM round driver 上；圖像 generations、edits、variations |
| [Embeddings、rerank、score、classify](docs/guides/MULTIMODAL.md) | 文字與多模態 embeddings、cross-encoder rerank、訓練過的分類頭 |

**營運與 console**

| 能力 | 內容 |
|---|---|
| [加速冷啟動準備](docs/guides/MODEL_SUPPORT.md) | `yunshu prepare <model>` 一次性重新排列 Flash-Next 的 n-gram 表（約 32 GB、數分鐘、無損；先檢查磁碟空間、可續跑，`--remove` 可還原）；之後伺服器自動使用（量測數字見[變更紀錄](CHANGELOG.md)）。console 的模型頁也能執行同一任務 |
| [網頁 console](docs/CONSOLE.md) | 即時請求階段、歷史、日誌、模型、下載、快取、測試、金鑰、設定、狀態島 |
| [Console 程序](docs/CONSOLE.md) | console 與引擎分開執行（連接埠 8100）：引擎離線時仍可用、歷史與請求紀錄、離線缺口 |
| [Console 自動跟隨引擎](docs/CONSOLE.md) | `yunshu console --engine auto` 在本機連接埠找出 Yunshu 引擎並跟隨最新啟動者；可在狀態島固定一個；歷史把每次引擎啟動分成獨立工作階段 |
| [API 金鑰與配額](docs/guides/AUTH_AND_KEYS.md) | 多把金鑰，含權限、到期、每鑰用量與每日配額 |
| [設定寫入與 CORS 編輯](docs/guides/AUTH_AND_KEYS.md) | 從 console 或 API 寫入引擎設定（需重啟者會提示）並編輯 CORS |
| [主機遙測](docs/guides/TELEMETRY.md) | 功耗、GPU 時脈、溫度、散熱與記憶體壓力、每請求能耗估計、Prometheus |
| [命令列](docs/guides/CLI.md) | setup、doctor、models list/pull/rm/show、top、service、補全與推論指令 |
| [品質閘門](docs/guides/VERIFICATION.md) | `yunshu-verify quality <model> --base REF --cand REF`：以 fp32 參考比較逐 token 的 KLD、regret 與 top-1，與基準配對，涵蓋 prefill、decode、並行列、spec 視窗、分段 prefill、APC 還原與長上下文；PASS / FAIL / INCONCLUSIVE |
| [Console 驗證頁](docs/CONSOLE.md) | `#/qa`：近期驗證執行、未通過的格子與原因、各類別覆蓋，從結果庫唯讀顯示 |
| [推測模式調校](docs/guides/CLI.md) | `yunshu tune spec <model>` 量測關閉推測、MTP head 與 DFlash2 草稿在單列與多列下的速度；`--write` 把最快者存為 `YUNSHU_DRAFT` |
| [登入服務](docs/guides/SERVICE.md) | launchd agent、重啟與日誌 |
| [設定](docs/CONFIGURATION.md) | 單一設定登錄表：環境變數、TOML 檔或 `--set` |
| [安全](docs/guides/AUTH_AND_KEYS.md) | 驗證 token、CORS 憑證規則、轉址時移除標頭、機密遮蔽、SSRF 防護 |
| [首次執行與疑難排解](docs/guides/FIRST_RUN.md) | 安裝、選擇模型、就緒檢查與修復 |
| [效能基準與準確度](docs/BENCHMARKS.md) | 每個數字的來源、重現方式與準確度檢查 |
| [模型生命週期控制](docs/CONSOLE.md) | 需驗證的載入／下載取消、本機與 Hugging Face 快照註冊、卸載影響提示 |


## 快速開始

模型選擇、外接儲存、就緒檢查與升級請參閱[首次使用指南](docs/guides/FIRST_RUN.md)。

需要 Apple Silicon、macOS 14 以上（M5 級 Mac 需要 macOS 26.2 以上才能使用 NAX 矩陣單元 kernel；較舊的 macOS 上 Yunshu 不用它們，啟動時記錄 `NAX disabled: macOS 26.2+ required`）、Python 3.13 以上與 [uv](https://docs.astral.sh/uv/)。

```bash runnable
uv tool install --python 3.13 "yunshu[vision]"      # or: brew install yuhuanstudio/tap/yunshu
yunshu doctor                                   # checks this Mac and says how to fix problems
yunshu pull mlx-community/Qwen3.5-9B-MLX-4bit
yunshu serve -m mlx-community/Qwen3.5-9B-MLX-4bit
```

以上安裝的是最新穩定版。`main` 之間的推送可能會在 PyPI 發布預發布版 `X.Y.Z.devN`；加上 `--prerelease allow`（`pip install --pre`）即可安裝。

伺服器在 `http://127.0.0.1:8000`。任何 OpenAI 或 Anthropic 客戶端都能直接使用：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")  # any key works
r = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Explain MLX in one sentence."}],
)
print(r.choices[0].message.content)
```

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8000", api_key="local")
msg = client.messages.create(
    model="local", max_tokens=512,
    messages=[{"role": "user", "content": "Explain MLX in one sentence."}],
)
print(msg.content[0].text)
```

模型放在 `~/.yunshu/models`（`yunshu config set models_dir PATH` 指定後續下載目錄，不搬動現有權重）；`serve -m org/name`
也會找 Hugging Face 快取，只有需要時才下載。`yunshu service install -m <model>` 讓伺服器在登入時啟動。

### 本地 console

本地網頁 console 顯示引擎正在做什麼並可管理它，支援英文、繁體中文與簡體中文。它是獨立的輕量程序
（`yunshu console`，不載入 MLX），由 `yunshu serve` 在引擎旁邊啟動，預設連接埠 8100：提供 console 與文件、
在同一個來源轉送引擎 API、並記錄歷史，所以引擎重新啟動或當機時仍可使用、仍持續記錄。它內建於 `yunshu` 套件
（pip、uv tool、Homebrew 安裝皆有），不需另外編譯：

```bash runnable
yunshu serve -m <model>
open http://127.0.0.1:8100/console/
yunshu console --engine http://mac-studio.local:8000
```

- **總覽**：即時請求階段、prefill 與 decode tok/s、prefill 條內的前綴快取命中區段、首 token 延遲、Metal 記憶體、
  主機功耗、時脈與溫度。
- **請求**與**日誌**：延遲分布（冷／暖）、推測接受率、請求歷史、取消；已遮蔽憑證的即時日誌，可搜尋與下載。
- **診斷**：資源讀數、健康檢查、Realtime 連線測試與支援包。
- **模型**、**下載**、**快取**：載入、卸載、預熱與容納檢查；從 Hugging Face 下載並顯示進度；檢視或清除
  RAM／WARM／SSD 前綴快取層。
- **推理測試**與 **API 接入**：串流對話（含推理）、比較、檢視程式碼；Claude Code、Codex、opencode、SDK 與 curl 的可貼上設定。
- **金鑰**與**設定**：含配額與用量的 API 金鑰、所有引擎設定（需重啟者會提示）與 CORS 編輯器。
- **比引擎活得久的歷史**：console 程序每秒讀取一次引擎（一小時內 1 秒解析度、一天 10 秒、30 天 1 分鐘）並保存請求紀錄
  （只有中繼資料），開啟時圖表與請求列表自動回補、引擎離線時段顯示為缺口，不必有瀏覽器開著。引擎離線時，console 會明確
  說明、保留文件、設定與最後的資料，並自動重新連線。
- 浮動的**狀態島**跟著你切換頁面，版面也適用於手機。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/zh-TW/requests-dark.webp">
  <img src="docs/images/console/zh-TW/requests-light.webp" alt="Requests and latency distribution">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/zh-TW/playground-dark.webp">
  <img src="docs/images/console/zh-TW/playground-light.webp" alt="Playground streaming a reply">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/zh-TW/keys-dark.webp">
  <img src="docs/images/console/zh-TW/keys-light.webp" alt="API keys with quotas and usage">
</picture>

<img src="docs/images/console/zh-TW/mobile-overview-dark.webp" alt="Console on a phone" width="260">

含截圖的逐頁導覽：[Console 說明](docs/CONSOLE.md)。

### Qwen3.8-27B

```bash runnable
yunshu pull Jundot/Qwen3.8-27B-oQ4e-mtp
yunshu pull incoai/Qwen3.8-27B-DFlash2          # optional drafter, picked up automatically
yunshu serve -m Jundot/Qwen3.8-27B-oQ4e-mtp
```

裝好草稿模型後，啟動日誌會顯示 `Speculative decoding: dflash`；沒裝時由模型自帶的 MTP 頭產生草稿。
`yunshu doctor -m <model>` 會回報選用的路徑，以及這台 Mac 的記憶體是否放得下。

### Qwen4-35B-A3B (official release)

```bash runnable
yunshu pull mlx-community/Qwen4-35B-A3B-oQ4e-mtp      # 35 GB on disk
yunshu serve -m mlx-community/Qwen4-35B-A3B-oQ4e-mtp
```

官方 Qwen4 發行版（`qwen4_moe`）就是 Flash-Next 架構，使用同一個 layer、kernel、MTP 推測解碼與精確前綴快取。
它的 tokenizer 與聊天協定在上游是遠端程式碼；雲樞直接用 checkpoint 內的 `tiktoken.model` 建出 tokenizer，並自行渲染官方的 Python 聊天協定，
所以不需要 `--trust-remote-code`。支援圖片輸入；DFlash2 草稿模型與稠密 `qwen4` 變體尚未支援。

### Qwen3.8-Flash-Next

```bash runnable
yunshu pull Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp      # 77 GB on disk; needs a large-memory Mac
yunshu serve -m Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp
yunshu prepare Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp   # optional one-time repack for faster cold starts
```

`yunshu doctor -m <model>` 會回報這台 Mac 是否放得下。大小與記憶體配置見[模型支援](docs/guides/MODEL_SUPPORT.md)。

### 從原始碼執行

```bash runnable
git clone https://github.com/YuhuanStudio/Yunshu.git && cd Yunshu
uv sync --extra vision
uv run yunshu serve -m <model>
```

要開發 console 本身，在 `frontend/` 執行 `pnpm install && pnpm dev`（見 [console 說明](docs/CONSOLE.md#developing-the-console)）。

## 運作方式

```
 OpenAI / Anthropic / Ollama clients ──► FastAPI gateway (one process)
                                           │  request validation, tool/reasoning parsing,
                                           │  server-side tools (web search / fetch / MCP)
                                           ▼
                                  engine (one MLX thread)
          ┌────────────────────────────────┴───────────────────────────────┐
   VLM round driver (every mlx-vlm model)                 round driver (mlx-lm text models)
   packed rows, per-row sampling                          packed rows or generic layer
   speculation: DFlash2 / MTP (Qwen3.5 family, Flash-Next)
   prefix cache: RAM ─► SSD ─► optional storage tiers
```

所有 GPU 工作都在同一條 MLX 執行緒上，請求之間不會互搶 GPU。每個回應在自己的生成結束時就回傳。

**Round driver。** 每個請求都是一個 row。row 先在自己的單 row 快取上 prefill，再加入 decode 批次（共用的 slot 緩衝區）；
一個步驟就是一種前向傳遞，不是對所有解碼中 row 的視窗做 decode 步驟，就是對等待中 prompt 的區塊做 prefill 步驟，
當有 row 在解碼且有 prompt 在等待時，兩者交替進行。底下有四個模型層：packed Qwen3.5 層、packed Flash-Next（Qwen4）層、
稠密文字層，以及通用層（每個解碼中的 row 各自呼叫一次模型自己的上游 forward，因此請求的輸出不受其他請求影響）。
`python/yunshu_engine/arch/` 下的每個架構套件以資料宣告其功能、別名與草稿模型；與其他家族共用的部分（attention、MLP、
GatedDeltaNet、KV、heads）則是 `python/yunshu_engine/blocks/` 中的區塊。詳見：[Round driver](docs/guides/ROUND_DRIVER.md)、
[Architectures](docs/ARCHITECTURES.md)。

**品質門檻。** 自 0.1.8 起，變更是在 `yunshu-verify quality` 為 PASS 時發布（逐 token 的 KLD、regret 與 top-1，
對照 fp32 參考，與基準做 block bootstrap 配對，並以基準的純算術變體之包絡線判定），而不是看輸出是否逐位元相同。
在不增加成本的地方保留列不變 kernel。[驗證](docs/guides/VERIFICATION.md)。

### 推測解碼

Qwen3.5 家族與 Flash-Next 的每個請求都是 round driver 的一個 row，row 可以單獨或與其他請求一起起草：

- **DFlash2**：獨立的區塊草稿模型，每輪提出多個 token；裝了相符的草稿模型就自動使用。
- **MTP**：checkpoint 自帶的多 token 預測頭；沒有草稿模型時的後備。
- **Prompt-copy 草稿**：當輸出開始重複 prompt 裡的文字（改程式碼、引用工具結果、多輪 agent），
  草稿會提出那段文字的後續，並在同一次驗證中檢查（`YUNSHU_SPEC_COPY_ROWS`，設 `0` 關閉）。同一個共用區塊服務每種層：Qwen3.5 的 MTP／DFlash 列、Flash-Next 的 MTP／DFlash 列（複製片段最多 7 個 token），以及稠密層與通用層在開啟推測時的 n-gram 列。

packed 層上的解碼與驗證矩陣乘法使用**列不變 kernel**：一個 token 的算術不取決於同一步驟中還有哪些其他 row，
因此在發布驗證的格子上，開啟推測解碼的貪婪輸出與關閉時一致。發布門檻是上述的品質門檻。
用 `YUNSHU_DRAFT` 選擇草稿（`mtp`、`off` 或草稿模型路徑）；`yunshu tune spec <model>` 會在你的硬體上量測各選項，
`--write` 會儲存最快的一個。

### 前綴快取（APC）

Qwen3.5 家族混合了 attention 層與遞迴的 GatedDeltaNet 層。遞迴狀態不能像 KV 快取那樣切回較早的
token，所以一般的前綴快取無法使用。Yunshu 在前綴邊界保存**精確的 checkpoint**（KV 加遞迴狀態），
以文字 token 及圖片像素／音訊特徵為鍵，所以快取命中的結果和冷預填完全相同。

| 層 | 位置 | 預設 |
|---|---|---|
| HOT | RAM 中可直接使用的陣列 | 開啟，依可用記憶體決定大小（`YUNSHU_APC_MEMORY_GB`） |
| WARM | RAM 中壓縮存放（無損 zstd，或有損 int8 / int4） | 關閉（`YUNSHU_APC_WARM`） |
| SSD | `~/.yunshu/cache/apc`，一個全域磁碟預算並保留剩餘空間，重開後仍在（每個 checkpoint 存入時即寫入，`YUNSHU_APC_PERSIST=store`，預設） | 開啟（`YUNSHU_APC_DISK`、`_DIR`、`_GB`） |
| 儲存層 | 外接 SSD、HDD、NAS（`YUNSHU_APC_DISK_TIERS`） | 關閉；會量測每個磁碟的速度，只有還原比重算快時才使用 |

重複或修改過的長 prompt、多輪對話與 agent 迴圈，會從最近的 checkpoint 還原，不必重新預填。後續輪次會重用它所接續的那則回覆的 decode 快取（`YUNSHU_NEXT_TURN_PREFILL`，預設 `decode`）。
對話變長時，同一段對話較舊的 checkpoint 會被取代，不會越堆越多。`yunshu cache status` 與
`yunshu cache gc` 可檢視與清理 SSD 快取。SSD 命中會經由 MLX 原生的 safetensors 讀取器還原
。在通過驗證的 27B / M5 Max 路徑上，預填預設為 split-invariant：
checkpoint 位於絕對 64-token 邊界，所以快取命中或下一輪預填過的前綴，產生的 token 與冷預填相同
（[詳情](docs/guides/INFERENCE.md#split-invariant-prefill-and-idle-keep-warm)）。記憶體吃緊的主機：設定
`YUNSHU_APC_MEMORY_GB=4` 與 `YUNSHU_PREFILL_BUFFER_CACHE_GB=1`（27B 峰值 37.2 -> 31.5 GiB，release gate 2026-10-08）；128 GB 主機維持預設值。
引擎不會把工作放進 swap：沒有記憶體餘裕的請求在佇列中等待（原因在 `x_yunshu`），壓力下 APC RAM 會釋出，放不下的模型在載入時就被拒絕（[詳情](frontend/docs/internals/memory.mdx)）。

### 結構化輸出

JSON schema、JSON object、regex 與 grammar 約束在解碼時強制執行（預設使用 llguidance），也包括
工具呼叫的參數。不支援的 schema 寫法會明確回錯，而不是默默忽略。

## API 相容性

| API | 路由 |
|---|---|
| OpenAI | `/v1/chat/completions`、`/v1/completions`、`/v1/responses`（HTTP 與 WebSocket）、`/v1/embeddings`、`/v1/models`、`/v1/audio/*`、`/v1/images/*`、`/v1/realtime`、`/v1/files`、`/v1/batches` |
| Anthropic | `/v1/messages`（thinking、tools、`cache_control`、伺服器工具 `web_search` / `web_fetch`、`mcp_servers`）、`/v1/messages/count_tokens`、`/v1/messages/batches`、Files |
| Ollama | `/api/chat`、`/api/generate` 與模型相關路由 |
| Gemini | `/v1beta/models/{model}:generateContent`、`:streamGenerateContent`、`:countTokens`、`/v1beta/models` |
| MCP | `/v1/mcp`（伺服器），以及請求中指定的遠端 MCP 伺服器 |
| Yunshu 擴充 | 請求即時階段（`/v1/requests`）、以請求 id 取消、預熱、截止時間、佇列標頭、串流中的預填進度、`/v1/yunshu/status` |

Chat 支援的參數：`tools` / `tool_choice` / `parallel_tool_calls`、`response_format`（`json_object`、
strict `json_schema`）、`stop`、`logprobs` / `top_logprobs`（串流也有）、`n`、`seed`、penalty、
`logit_bias`、`reasoning_effort`（推理內容另外回傳）、含 usage 的串流，以及 `usage` 中的快取 token 數。
錯誤使用各 API 自己的格式。擴充欄位都有命名空間（`x_yunshu`、`X-Yunshu-*`），官方 SDK 會忽略。
完整矩陣與每一列的驗證方式見 [API surface](docs/guides/API_SURFACE.md)。

### 型別化決策

`POST /v1/decisions`（以及 System One 格式 `/v1/systemone`）讓決策 checkpoint 針對文字或圖片回答
是非（predicate）、選擇（choice）與分級（score）問題。一次前向傳遞就回傳帶機率的型別化答案，
不生成任何 token；數值異常時回傳拒答，絕不捏造機率。目前支援 Cloudflare Clef / Clef-flash 的 MLX
checkpoint；OpenJev、Laya、D1 等其他決策頭尚未支援。

```python
decision = client.decisions.create(
    model="abenzerps/Clef-MLX",
    input="The customer asks for a refund after a broken delivery.",
    questions=[{"type": "choice", "name": "route", "instructions": "Choose the support team.",
                "choices": [{"value": "support"}, {"value": "sales"}]}],
)
print(decision.answers)  # typed value, confidence, every option's probability
```

[決策](docs/guides/DECISIONS.md)、[Evals](docs/guides/EVALS.md)、[網頁搜尋](docs/guides/WEB_SEARCH.md)與 [Tavily API](docs/guides/TAVILY.md)

## 程式碼 agent

```bash runnable
yunshu launch claude      # or: codex, opencode
```

`yunshu launch` 會讀取所服務模型的卡片（上下文長度、輸出上限、推理等級），再啟動指向 Yunshu 的 agent。
Codex（`~/.codex/config.toml` 加模型目錄）、opencode（`~/.config/opencode/opencode.json`）與 Pi 會寫入設定檔（舊檔先備份）。
Claude Code 只取得環境變數（不會寫入 `~/.claude` 下任何檔案），並裝上狀態列，即時顯示預填進度、解碼速度與快取命中（你已有自己的狀態列則不裝）。
`yunshu launch claude --dry-run` 會印出將設定的內容；`yunshu launch list` 顯示已安裝的工具。

- **Claude Code**：Messages API，含串流、thinking、`/context` 用的 `count_tokens`、模型探索，以及由
  Yunshu 在伺服器端執行的 WebSearch 工具。
- **Codex**：Responses API，含推理項目、function call、本地壓縮與 `web_search`。
- **opencode**：Chat Completions，含工具與 usage。
- **Pi**：由 `yunshu launch pi` 設定。

伺服器端搜尋預設以 best-effort DuckDuckGo HTML、Wikipedia 與已設定的 keyed providers 並行查詢；查詢會離開本機。`YUNSHU_WEB_SEARCH_PROVIDER=none` 可停用。SearXNG 為選用；請求指定的 MCP 伺服器由 gateway 連線。
各 agent 實際呼叫了什麼、怎麼驗證的，見 [Agent 相容性](docs/guides/AGENT_COMPAT.md)。

## 效能

**Qwen4-35B-A3B oQ4e，0.1.8 版**（所有引擎使用同一台 M5 Max 128 GB；checkpoint 為 `Qwen4-35B-A3B-oQ4e-mtp`；Yunshu
`e42118d65`、oMLX main `3cd3ec7c`、Splash 1.7.7 以預設值執行，預設包含其 DFlash2 草稿模型；3 次中位數，每個工作一個 server；
plain 列為 Yunshu `YUNSHU_DRAFT=off` 與關閉推測的 oMLX；最後兩欄為正值時代表 Yunshu 較好）：

| 項目 | Yunshu | oMLX | Splash | 對 oMLX | 對 Splash |
|---|---|---|---|---|---|
| code1k decode tok/s，plain（Splash：推測開） | 124.5 | 130.4 | 304.5 | -4.5% | -59.1% |
| code1k decode tok/s，MTP（Splash：推測開） | 186.3 | 190.0 | 304.5 | -2.0% | -38.8% |
| code，8 並行 row tok/s，plain | 411.8 | 447.6 | 983.9 | -8.0% | -58.1% |
| 冷 TTFT 8k 秒 | 1.77 | 1.67 | 1.65 | -6.2% | -7.4% |
| 冷 TTFT 128k 秒 | 36.31 | 29.93 | 31.17 | -21.3% | -16.5% |
| 暖 TTFT 32k 秒 | 0.174 | 0.602 | 0.034 | +71.1% | -412.0% |
| 8k 之後的 decode tok/s | 104.3 | 118.5 | 173.0 | -12.0% | -39.7% |
| 128k 之後的 decode tok/s | 95.3 | 93.8 | 150.4 | +1.5% | -36.7% |
| 32k 峰值記憶體 GiB | 40.4 | 36.8 | 24.8 | -9.9% | -63.2% |

尚未進入 oMLX 個位數百分比以內的項目：8K prompt 之後的 decode（-12.0 %）與 128K 冷 TTFT（-21.3 %）。落後 oMLX 2 至 10 % 的項目：
plain 與 MTP decode、並行 row、32K 之後的 decode、32K 以內的冷 TTFT 與峰值記憶體。領先 oMLX 的項目：暖 TTFT（約 3 倍）與 128K 之後的 decode。
Splash 在每一格的 decode 與記憶體都領先兩者。完整表格（18 格）與方法見 [0.1.8 變更紀錄](CHANGELOG.md)；這些差距留待下一版處理。

**Qwen3.8-27B，有日期的基準**（0.1.7 版資料，不代表目前排名）：完整比較 2026-11-04 至 11-08 · M5 Max 128 GB · Qwen3.8-27B 4-bit · 程式碼 prompt，輸出 512 token · greedy · 2–3 次中位數。雲樞 0.1.7.dev0（round driver）。對手：Splash 1.5.0、llama.cpp b12061、oMLX 0.7.3、mlx-lm／mlx-vlm server、mlx-serve，以及另一個引擎的兩個版本（對手 A 1.1.8／1.2.1）。

| Context | Yunshu decode tok/s | Best competitor decode tok/s | Yunshu cold / warm / follow-up TTFT s | Best competitor follow-up TTFT s |
|---|---|---|---|---|
| 32K | 191.2 | 238.7 (competitor A 1.1.8) | 32.85 / 0.044 / 1.022 | 0.433 (llama.cpp b12061) |
| 64K | 107.5 | 122.7 (competitor A 1.1.8) | 74.67 / 0.140 / 0.473 | 0.182 (competitor A 1.1.8) |
| 128K | 80.9 | 96.5 (competitor A 1.1.8) | 186.82 / 0.273 / 0.583 | 0.318 (competitor A 1.1.8) |

對手 A 在所有深度的 27B 解碼領先（雲樞 −12 至 −20 %；一般文字 prompt −15 至 −16 %）。Splash 在 32K、64K 冷 TTFT 較低（30.6／73.1 秒），128K 則雲樞較低。32K 暖快取 TTFT 雲樞最低；64K、128K Splash 較低（0.108／0.148 秒）。接續 TTFT 在所有深度落後。對手版本在這次之後已更新。之後只量雲樞自己的結果在 [PERF_TREND](docs/reports/PERF_TREND.md)；在 0.1.8 中，接續回合改為就地從回覆的快取續跑後，Qwen3.8-27B 的 32K 接續 TTFT 由 0.192 秒降到 0.14 秒，完全相同的重試由 2.95 秒降到 0.05 秒（配對執行，不屬於本比較）。不少雲樞格多跑了一次未規劃的第三輪，只在這一項稽核檢查失敗；Kapitsa 因執行中自行更換二進位檔而排除。每個深度僅一個 prompt，不代表一般排名。

0.1.8 其他實測的變化（細節見變更紀錄）：Qwen4 在 128K 的 decode 33.0 → 47.95 tok/s；GLM-5.3 32K 接續 TTFT 80.3 → 2.9 秒；
DeepSeek-V4-Flash 32K 接續 104.7 → 2.1 秒；Gemma 4 E4B 8 並行 row 53.0 → 172.8 tok/s；Qwen3.5-35B MoE 搭配其 MTP 頭的 8K 程式碼
84.3 → 133.3 tok/s。

[Evidence and limits](docs/BENCHMARKS.md#where-yunshu-stands); [0.1.5 history](docs/reports/RELEASE_015_BENCHMARKS.md).

## 模型

第一梯隊（調校、完整比較）：**Qwen3.8-27B**、**Qwen3.8-Flash-Next** 與官方 **Qwen4-35B-A3B**。其餘模型走下列通用路徑；各家族的狀態見[模型支援](docs/guides/MODEL_SUPPORT.md)。

| 模型 | 服務路徑 |
|---|---|
| Qwen3.5 / 3.6 / 3.8 家族（優先調校 Qwen3.8-27B） | Round driver（packed Qwen3.5 layer），含前綴快取與 MTP / DFlash2 推測解碼；Qwen3.5-35B MoE 以其原生 MTP 頭草稿 |
| Qwen3.8-Flash-Next 與 Qwen4-35B-A3B | Round driver（packed Flash-Next layer），含前綴快取、MTP、DFlash2 草稿與 QSA 稀疏注意力快取；`yunshu prepare` 重新打包 n-gram 表以加快冷啟動 |
| GLM-5.3 / GLM-5.3-Flash、DeepSeek-V4-Flash | 大記憶體 Mac 上的通用層：實測的記憶體准入、視窗／壓縮／池化快取的前綴快取、可選的 MoE expert 串流，以及需明確開啟的 checkpoint 頭（`YUNSHU_GENERIC_HEAD`，實驗性） |
| 其他 mlx-vlm 模型（Gemma、Qwen-VL、Qwen-Omni、Inkling-2-Mini…） | 同一個 round driver（通用層：每個解碼中的 row 各自呼叫一次上游模型，家族允許時並行 row 同步前進，因此輸出不受其他請求影響）；預設不草稿：n-gram / suffix 草稿對帶 `spec_decode` 的請求或 `YUNSHU_NGRAM_DEFAULT=1` 啟用；Gemma 4 assistant 或 draft LM（`YUNSHU_GEMMA4_ASSISTANT`、`YUNSHU_DRAFT_MODEL`）；模型支援時可輸入圖片、音訊、影片；快取版面允許時使用前綴快取 |
| 純文字模型 | 同一個 round driver（稠密或通用文字層），含約束、工具與 logprobs |

`/v1/models` 會回傳每個模型的資訊卡：上下文長度、輸出上限，以及實際支援哪些輸入與功能。

## 其他能力

| 能力 | 端點 | Extra |
|---|---|---|
| Qwen3-Omni 語音對語音 | `/v1/omni/speech/stream`（[範例](examples/talk.py)） | `omni` |
| Realtime 語音、ASR、TTS | `/v1/realtime`、`/v1/audio/transcriptions`、`/v1/audio/speech` | `audio` |
| OCR | `/v1/ocr`（GLM-OCR，跑在 VLM round driver 上） | `vision` |
| 圖片生成與編輯 | `/v1/images/generations`、`/v1/images/edits` | `generation` |
| Embeddings、rerank、相似度 | `/v1/embeddings`、`/v1/rerank`、`/v1/score` | `embeddings` |

## 命令列

| 指令 | 用途 |
|---|---|
| `yunshu setup` / `yunshu doctor` | 選擇模型；檢查這台 Mac、相依套件與模型，並說明怎麼修 |
| `yunshu pull` / `yunshu model` | 下載與管理模型 |
| `yunshu serve` / `yunshu service` | 執行伺服器，或安裝成登入時啟動的服務 |
| `yunshu console` / `yunshu completion` | 單獨執行網頁 console 進程；shell 補全腳本 |
| `yunshu prepare` | 一次性重新排列，加快 Flash-Next 冷啟動 |
| `yunshu launch` / `yunshu statusline` | 啟動接好 Yunshu 的程式碼 agent；引擎即時狀態列 |
| `yunshu chat`、`complete`、`embed`、`transcribe`、`speak`、`ocr`、`image` | 在終端機使用執行中的伺服器 |
| `yunshu status`、`cancel` | 伺服器狀態、取消進行中的請求 |
| `yunshu top` | （0.1.5）即時終端儀表板：模型、進行中的請求、tokens/s、記憶體、快取、推測解碼統計（`--once` / `--json` 供腳本使用） |
| `yunshu config` | 實際生效的設定與來源 |
| `yunshu cache status` / `gc` | 檢視與清理 SSD 前綴快取 |
| `yunshu bench`、`eval`、`diagnose` | 效能測試、準確度評測、系統診斷 |
| `yunshu tune spec MODEL` | 在你的模型上量測關閉推測、MTP 頭與 DFlash2 草稿（散文、程式碼、數學與你自己的提示，一列與多列，短回覆與長回覆），並顯示最快的一種；`--write` 將其存為 `YUNSHU_DRAFT`；`--drafters` 另比較每個相符的 DFlash2 草稿及其精度（bf16 / 8 / 4 位元；輸出相同，可存最快的），`--targets` 量測磁碟上同一模型的其他量化及其快取的品質數字（輸出不同：只回報，從不寫入） |

每個指令都有 `--help`。

## 設定

所有設定都走同一個註冊表：環境變數、TOML 檔（`yunshu serve --config yunshu.toml`）或
`--set KEY=VALUE`。`yunshu config` 會顯示實際生效的值與來源。常用的：

| 設定 | 用途 |
|---|---|
| `YUNSHU_DRAFT` | 草稿選擇：`mtp`、`dmtp`（MTP 頭與 DFlash2 草稿一起用）、`off` 或草稿模型路徑 |
| `YUNSHU_SPEC_COPY_ROWS` | prompt-copy 草稿寬度（`0` = 關閉） |
| `YUNSHU_APC_MEMORY_GB`、`YUNSHU_APC_DISK_GB`、`YUNSHU_APC_DISK_DIR` | 前綴快取的 RAM、SSD 預算與位置 |
| `YUNSHU_APC_DISK_TIERS` | 額外的儲存層，例如 `/Volumes/Ext/apc@200,/Volumes/NAS/apc` |
| `YUNSHU_NEXT_TURN_PREFILL` | 後續輪次重用：`decode`（預設，重用回覆的 decode 快取）或 `exact`（逐位元相同的重新預填） |
| `YUNSHU_APC_WARM`、`YUNSHU_KV_PRECISION` | 有損的省記憶體選項（預設關閉） |
| `YUNSHU_AUTH_TOKEN`、`YUNSHU_QUEUE_LIMIT` | API key 與請求佇列上限 |

所有設定見 [設定](docs/CONFIGURATION.md)。

## 文件

- [Console](docs/CONSOLE.md)：每個頁面與截圖；[CLI](docs/guides/CLI.md)：首次啟動、模型、launchd、JSON 與 shell completion
- [推論功能](docs/guides/INFERENCE.md)、[Round driver](docs/guides/ROUND_DRIVER.md)、[Architectures](docs/ARCHITECTURES.md)、[多模態端點](docs/guides/MULTIMODAL.md)、[模型支援](docs/guides/MODEL_SUPPORT.md)、[模型接入](docs/guides/MODEL_BRINGUP.md)
- [客戶端](docs/guides/CLIENTS.md)：curl、OpenAI / Anthropic SDK、Open WebUI、agent
- [API surface](docs/guides/API_SURFACE.md)、[API 延伸](docs/guides/API_EXTENSIONS.md)、[API 參考](docs/API.md)、[傳輸方式](docs/guides/TRANSPORTS.md)
- [決策](docs/guides/DECISIONS.md)、[Evals](docs/guides/EVALS.md)、[網頁搜尋](docs/guides/WEB_SEARCH.md)、[Tavily API](docs/guides/TAVILY.md)
- [Agent 相容性](docs/guides/AGENT_COMPAT.md)
- [驗證、金鑰、設定與 CORS](docs/guides/AUTH_AND_KEYS.md)、[遙測](docs/guides/TELEMETRY.md)
- [KV 快取分層](docs/guides/KV_CACHE_MATRIX.md) 與 [prompt caching API](docs/guides/PROMPT_CACHING_APIS.md)
- [效能測試](docs/BENCHMARKS.md)、[準確度](docs/guides/ACCURACY.md)與[驗證](docs/guides/VERIFICATION.md)（品質門檻）
- [路線圖](docs/ROADMAP.md)
- [首次執行](docs/guides/FIRST_RUN.md)、[背景服務](docs/guides/SERVICE.md)、[疑難排解](docs/guides/TROUBLESHOOTING.md)、[設定](docs/CONFIGURATION.md)、[變更紀錄](CHANGELOG.md)

## 隱私

不傳送使用統計或當機報告。主機遙測（功耗、溫度、記憶體）只在本機取樣供主控台使用，不會離開這台機器（[說明](docs/guides/TELEMETRY.md)）。Yunshu 只在下載模型、連到你設定的網頁搜尋／MCP 服務，以及請求
要求抓取網頁時才對外連線。

## 基礎與授權

[MLX](https://github.com/ml-explore/mlx)、[mlx-lm](https://github.com/ml-explore/mlx-lm)、
[mlx-vlm](https://github.com/Blaizzy/mlx-vlm)、[mlx-audio](https://github.com/Blaizzy/mlx-audio)。
移植與衍生自 [oMLX](https://github.com/jundot/omlx) 及其他專案的 kernel 保留其授權聲明，見 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)。Yunshu 採用
Apache 2.0：[LICENSE](LICENSE)。
