import assert from "node:assert/strict";
import { test } from "node:test";
import { downloadFailure, loadFailure } from "../src/load-failure.ts";
import { loadModelMessages } from "../src/i18n/index.ts";

await loadModelMessages(); // whatever says why a load failed loads them first

// The sentences the engine really raises while it loads a checkpoint (engine_load.py, model_manager.py).
test("the known load failures are told by cause", () => {
  for (const [raw, word] of [
    ["No safetensors in /models/x", "模型檔案不完整"],
    ["the checkpoint has no tokenizer", "分詞器"],
    [
      "x needs its own Python code (tokenizer or processor) to load, and Yunshu does not run a",
      "自帶的程式碼",
    ],
    [
      "Cannot free enough memory: 'a' needs 15.5 GiB, pinned models hold 20.0 of the 24.0 GiB budget",
      "記憶體不足",
    ],
    ["Loading 'a' waited 120 s for room (x); retry in 5 s", "記憶體不足"],
    [
      "model_type 'foo' is implemented only in mlx-lm. Yunshu loads and generates through mlx-vlm only",
      "還不支援",
    ],
    [
      "'/m/a' is an encoder that does not generate text (a masked language model)",
      "搭配其他模型",
    ],
    ["Model load cancelled", "取消"],
    ["something nobody has seen", "模型無法載入"],
  ])
    assert.ok(loadFailure(raw).includes(word), `${raw} -> ${loadFailure(raw)}`);
});

test("the known download failures are told by cause", () => {
  for (const [raw, word] of [
    ["ConnectionError: reset", "連線中斷"],
    ["401 Client Error: gated repo", "權杖"],
    ["404 Not Found", "找不到"],
    ["[Errno 28] No space left on device", "磁碟空間不足"],
    ["odd", "下載失敗"],
  ])
    assert.ok(downloadFailure(raw).includes(word), raw);
});
