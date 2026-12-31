# 即時對話：`/v1/realtime` 上的全雙工

全雙工模型邊說邊聽。它每次聽一秒麥克風聲音，可附一張鏡頭或螢幕畫面，自己決定要繼續聽還是開口。不需要語音活動偵測、
語音辨識模型或另外的語音合成模型。MiniCPM-o 5.5 就是這種模型（見 [MiniCPM-o](MINICPM_O.zh-TW.md)）。

`session.created.session` 裡有 `x_yunshu_duplex` 的連線使用本頁的協定；其他模型沿用一般的
[Realtime](TRANSPORTS.md) 行為。只有出現這個欄位時才顯示即時對話的介面。完整的事件清單與欄位說明在
[英文版](REALTIME_DUPLEX.md)。

## 試用

```bash
uv run yunshu serve -m /path/to/MiniCPM-o-5_5-4bit --port 8000
uv run --with openai --with sounddevice --with numpy python examples/live_talk.py          # 麥克風，請戴耳機
uv run --with openai --with numpy python examples/live_talk.py --wav question.wav --out reply.wav
```

[`examples/live_talk.py`](../../examples/live_talk.py) 用的是 OpenAI 官方客戶端套件，附一個工具；加上 `--image`
可讓模型每秒看一張圖。請戴耳機，或開啟收音裝置的回音消除：伺服器不會把模型自己的聲音從麥克風中去掉。

## 聲音與畫面

- 輸入與 OpenAI 相同：24000 Hz、單聲道、16 位元 PCM（base64）。GA 格式可宣告其他取樣率（8000、16000、24000、
  44100、48000），或 G.711（`audio/pcmu`、`audio/pcma`）。實際送出的取樣率要與宣告一致。
- 持續送麥克風聲音，安靜也要送：模型靠它回答與結束發言。全零的靜音會自動補上很小的底噪。
- 依麥克風的速度送即可。工作階段開啟需要幾秒，機器忙碌時可能稍微落後，按時送出的客戶端不會因此被拒絕。
- 每秒最多一張圖（base64 data URL，最大 4096×4096，超過 1024 會縮小）。
- 輸出是 24000 Hz PCM，文字逐字稿跟隨已送出的聲音。

## 一般 Realtime 客戶端

`turn_detection`、降噪、`speed` 等設定會被接受，`session.updated` 回報實際生效值（模型自己決定發言時機）。`alloy`、`marin` 等 OpenAI 聲音名稱代表檢查點的預設聲音（排序第一個，
也就是英文聲音）；要用中文聲音請指定 `zh`。

## 使用者的字幕

說話的模型只寫下自己說的話。要看使用者說了什麼，照平常的寫法指定語音辨識模型
（`session.audio.input.transcription.model`，beta 為 `input_audio_transcription.model`，可加 `language`），由伺服器上的
語音辨識在對話旁寫下來。每段話（約 0.7 秒安靜結束，最長 20 秒）成為一個使用者項目（`conversation.item.created`），
接著是 `conversation.item.input_audio_transcription.delta` / `.completed`，失敗則為 `.failed` 並附原因；名稱不認得時用
已載入的辨識模型，完全沒有時回報錯誤而對話繼續。辨識會在對話運算時讓路，所以字幕寧可落後也不會拖慢對話。
沒有指定模型就沒有字幕。

## 打字與應用程式事件

對話進行中可以打字，應用程式也能告訴模型工具呼叫以外的事（計時器、感測器、背景工作完成）。兩者都隨下一秒聲音送達。

```json
{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"改成星期四"}]}}
{"type":"x_yunshu.duplex.app_event","kind":"timer","text":"十分鐘計時器時間到了。"}
```

`kind` 可省略；文字 1 到 2000 字。模型看到事件後要不要開口、何時開口由它決定，請在 `instructions` 說明。

## 工具

使用標準的 Realtime 函式定義。收到 `response.function_call_arguments.done` 後執行一次，再送回：

```json
{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"fc_call_000001","output":"現在是下午三點。"}}
```

工具執行期間請持續送聲音，對話會繼續。

## 何時開口

模型每秒比較「聽」與「說」的機率，超過門檻（預設 0.3）才自行開始回覆。用 `session.update` 的
`x_yunshu_speak_threshold`（0 到 1）調整，對話中也可改；`1` 表示只聽不主動開口。每個 `x_yunshu.duplex.step`
都附上該秒的 `speak_probability`。

## 打斷與長時間對話

- 打斷：客戶端先停止播放，再送 `response.cancel`（或 `output_audio_buffer.clear`）；也可以直接插話。
- 長度：快取滿了（32768 個位置，約二十分鐘聲音）時，最舊的內容會離開，指示、工具、聲音與最近幾分鐘保留，
  所以很久以前說過的話可能不記得。約三到四小時後工作階段會結束並說明原因，請重新連線。
- 模型卸載、裝置錯誤或記憶體壓力會讓工作階段明確結束（`duplex_ended`）。

## 目前還沒有

- 不支援僅文字輸出與逐回覆覆寫設定。
- 即時對話沒有 WebRTC／SIP；沒有思考通道；工具結果要整段一次送回。
- 無法用自己的錄音當聲音。
- 模型自己判斷：工具還沒回來時，曾出現模型自行編造答案（例如時間）的情況。請在 `instructions` 要求它先說正在等，
  重要答案要對照工具結果。
- 要先後使用兩個工具的事還不可靠：請它先查某人住哪裡、再查當地天氣，它會同時呼叫兩個並猜一個城市。
  請改給它一個能一次做完的工具。
- 可以把工作交給背景時，有些簡單問題（例如推薦三道小吃）它也會交出去。
