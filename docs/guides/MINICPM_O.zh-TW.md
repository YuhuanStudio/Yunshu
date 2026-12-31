# MiniCPM-o 5.5

35B 的混合專家模型：讀文字、圖片、影片與語音，用文字或語音（中文與英文）回答。Yunshu 以一般模型的方式在
`/v1/chat/completions` 提供它。授權：Apache-2.0。

在 Mac 上的記憶體：載入後約 22 GB，說話時約 24 GB。

## 取得模型

把發行版（73 GB 的 bf16 分片；磁碟上一次只需要一個分片）轉成 4-bit 檢查點，再加上聲音：

```bash
python scripts/convert_minicpm_o.py openbmb-MiniCPM-o-5_5/ MiniCPM-o-5_5-4bit/
python scripts/convert_minicpm_voice.py RELEASE_VOICE_DIR MiniCPM-o-5_5-4bit/
```

`RELEASE_VOICE_DIR` 內含發行版的 `token2wav_causal_vocoder` 資料夾與兩段參考錄音。聲音轉檔需要 `onnx` 與
`onnxruntime`，執行服務時不需要。

```bash
yunshu serve -m MiniCPM-o-5_5-4bit
```

## 圖片

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "MiniCPM-o-5_5-4bit",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
    {"type": "text", "text": "這裡寫了什麼？"}]}]}'
```

一則訊息放多張圖片、以及引用先前回合的圖片，都可以。

## 影片

`video_url` 會拆成一張張附上時間的圖片，因此可以問「發生了什麼、什麼時候」。整段影片最多取八個畫面（平均分布），
短於兩個畫面間隔的事件可能漏掉。影片中的聲音不會被聽到。

## 語音回答

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "MiniCPM-o-5_5-4bit",
  "modalities": ["text", "audio"],
  "audio": {"voice": "zh", "format": "wav"},
  "messages": [{"role": "user", "content": "打個招呼，然後從一數到五。"}]}'
```

`voice` 為 `zh` 或 `en`。使用 `stream: true` 時，回答一邊寫一邊送出 24 kHz 的 PCM16 聲音；在 M5 Max 上，
送出請求後約 0.75 秒聽到第一個聲音。`/v1/omni/speech/stream` 與 Realtime API 使用相同的聲音。
目前還不能指定你自己的聲音。

## 工具與前綴快取

`tools` 的用法與其他模型相同。含圖片、影片或音訊的對話，下一回合會重用已經算過的部分。

## 限制

- 尚未提供「邊說邊聽」（全雙工）。
- 只有發行版的兩種聲音。
- 一段影片最多八個畫面，影片聲音會被忽略。
- 一個請求不能放多組獨立對話：請同時送出多個請求，伺服器會並行處理。
