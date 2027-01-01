# Native Neural Engine runtime

`yunshu_engine.ane.native` drives the Apple Neural Engine (ANE) without Core ML. It is used by two lossy options: the [FFN split](ANE_FFN_SPLIT.md) and running embedding or rerank models on the ANE (`YUNSHU_AUX_PLACEMENT`). The GPU paths are the default.

## How the runtime behaves

- `NativeSession.try_create` builds a small Objective-C++ library with `clang++` on first use, in a cache directory the caller supplies. Importing the module needs no Xcode project, Core ML runtime, MLX or Metal.
- The caller passes MIL program text, a weight blob, surface shapes and the cache directory.
- Apple's private ANE framework is resolved at run time. Each selector's argument and return encoding is checked before any private message is sent.
- A missing or changed interface, a build error or a model failure returns unavailable. `run` returns `None` on failure; discard the output and use the GPU. A failed session is retired for good.
- In-flight state is kept after a timeout, so the ANE service cannot access freed surfaces.

The MIL builder supports fp16 and symmetric per-channel int8 weights, with `up * 2**h_exp` and `down * 2**-h_exp` to reduce intermediate underflow. Neither is bit-identical to MLX bf16 arithmetic, and int8 adds weight quantization. Core ML's `CPU_AND_NE` allows CPU fallback, so only native `_ANEClient` evaluation shows which device ran.

## Embedding and rerank models

`python/yunshu_engine/ane/` also builds whole transformer layers:

- `encoder_program.py`: BERT, XLM-R and Whisper encoder layers (LayerNorm, masked multi-head attention, tanh-GELU);
- `qwen3_program.py`: Qwen3 decoder layers (RMSNorm with an fp16 pre-scale, per-head q/k RMSNorm, RoPE with cos and sin tables as inputs, GQA, a packed block-diagonal causal mask, SwiGLU);
- `small_models.py` runs them.

Sequences are packed into buckets of 128, 256 or 512 tokens, kept apart by a block-diagonal mask, so one pass over the weights serves many of them. The weights are constants of the compiled program. Everything that is not a large matmul (embedding lookup, first and final norm, pooling, classifier head) runs on the CPU in fp32. The device runs fp16, so every output is lossy.

RMSNorm pre-scales are calibrated per layer and norm site, because an outlier channel of 6000 and layer-0 inputs of 0.05 cannot share one fp16 scale. The int8 weight option would halve the weight bytes but costs accuracy in the last layers, so it is off.

`YUNSHU_AUX_PLACEMENT=rerank=ane` runs bge-reranker (XLM-R) and Qwen3-Reranker this way, and `embedding=ane` runs BERT / XLM-R sentence encoders and Qwen3-Embedding. A checkpoint without a native program stays on the GPU, with a typed reason in the log.

## Two traps when writing programs

- The runtime binds input surfaces in the **alphabetical order of the argument names**. A program whose names sort in another order runs silently wrong when two inputs share a shape, and fails to start otherwise.
- A program must not contain operations whose results are never used.

## Research APIs and measurement

- A prototype can build the library against an installed MLX include and lib directory. `try_alias` wraps a surface as an MLX array with `from_dlpack(copy=False)` and keeps a reference to it, and `wait_mlx` adds the device-side wait. A two-second watchdog releases GPU waits on failure. These are research APIs; the serving split uses them only under the conditions above.
- `scripts/research/anenative_pilot.sh` runs the pilot and `scripts/research/anenative_micro.sh` compares the same weights on the GPU, native ANE and Core ML, under the GPU queue. It writes JSONL ending in `complete: true` only after every cell passes its checks. Draw no speed conclusion without a paired timing receipt.
- Splash 1.4.0 (Apache-2.0) is the source of the runtime; it is pinned in `vendor.json` and credited in `THIRD_PARTY_NOTICES.md`.
