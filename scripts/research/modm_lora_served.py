"""Served per-request LoRA check (MODM F1): a real server on a model dir carrying a real adapter, greedy replies with and
without ``lora_adapter``. The adapter is random low-rank deltas over layers 0..N of q/v/down (numpy, no MLX); the check is that
the adapter reply differs from the base reply and equals another checkout's reply for the same adapter.

  make:  python modm_lora_served.py make SRC_MODEL_DIR DST_DIR     (symlinks the model files, writes adapters/one)
  run:   python modm_lora_served.py run MODEL_DIR PORT OUT_DIR    (PYTHONPATH selects the checkout; launch via gpuq run)
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RANK, SCALE, LAYERS = 8, 20.0, 12


def make(src: str, dst: str) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    s, d = Path(src), Path(dst)
    d.mkdir(parents=True, exist_ok=True)
    for f in s.iterdir():
        link = d / f.name
        if not link.exists():
            link.symlink_to(f)
    cfg = json.loads((s / "config.json").read_text())
    hid, inter = cfg["hidden_size"], cfg["intermediate_size"]
    heads, kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or hid // heads
    shapes = {
        "self_attn.q_proj": (hid, heads * hd),
        "self_attn.v_proj": (hid, kv * hd),
        "mlp.down_proj": (inter, hid),
    }
    rng = np.random.default_rng(7)
    tensors = {}
    for layer in range(LAYERS):
        for name, (i, o) in shapes.items():
            p = f"model.layers.{layer}.{name}"
            tensors[f"{p}.lora_a"] = (rng.standard_normal((i, RANK)) * 0.05).astype(
                "float32"
            )
            tensors[f"{p}.lora_b"] = (rng.standard_normal((RANK, o)) * 0.05).astype(
                "float32"
            )
    a = d / "adapters" / "one"
    a.mkdir(parents=True, exist_ok=True)
    (a / "adapter_config.json").write_text(
        json.dumps({"lora_parameters": {"rank": RANK, "scale": SCALE}})
    )
    save_file(tensors, str(a / "adapters.safetensors"))
    print("adapter written", a)


def post(base: str, body: dict) -> dict:
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"content-type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=300).read().decode())


def run(model: str, port: int, out: str) -> None:
    base = f"http://127.0.0.1:{port}"
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "--model",
            model,
            "--port",
            str(port),
        ],
        env=dict(os.environ),
        start_new_session=True,
    )
    result: dict = {}
    try:
        for _ in range(300):
            try:
                if (
                    urllib.request.urlopen(base + "/health/ready", timeout=3).status
                    == 200
                ):
                    break
            except Exception:
                time.sleep(2)
        msgs = [{"role": "user", "content": "Write two sentences about the sea."}]
        body = {"model": "m", "messages": msgs, "max_tokens": 48, "temperature": 0}
        result["base"] = post(base, body)["choices"][0]["message"]["content"]
        result["lora"] = post(base, {**body, "lora_adapter": "one"})["choices"][0][
            "message"
        ]["content"]
        result["base_again"] = post(base, body)["choices"][0]["message"]["content"]
        result["differs"] = result["base"] != result["lora"]
        result["base_stable"] = result["base"] == result["base_again"]
    finally:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()
    (Path(out) / "result.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False)
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[2], int(sys.argv[3]), sys.argv[4])
