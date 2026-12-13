# Native ANE phase 1

`yunshu_engine.ane.native` is the optional native runtime under the opt-in, lossy
[Neural Engine FFN split](ANE_FFN_SPLIT.md) (`YUNSHU_ANE_FFN_SPLIT=splash`). The sections
below record the phase-1 research: the fp16 and constant-int8 programs it measured, none of
which is a serving path or a claim of lossless arithmetic. The GPU paths remain the default.

`NativeSession.try_create` builds a small Objective-C++ dylib using `clang++` on
first use, in an explicitly supplied cache directory. No Xcode project, Core ML
Python runtime, MLX import, or Metal work is needed to import the module. A caller
must pass MIL text, a weight blob, surface shapes and that cache directory.
Apple's private ANE framework is resolved dynamically. Each selector's argument
and return encoding is checked before any private message is sent. Missing or
changed interfaces, compiler/build errors and model failures return unavailable.
`run` returns `None` on evaluation failure; the caller must discard the output
and use the GPU. A failed session is permanently retired. The C ABI retains
in-flight state after a timeout so the service cannot access freed surfaces.

The adapted Splash runtime provides IOSurface-backed, channel-major fp16 memory
and Metal shared-event completion. Phase 1 copies inputs and outputs through
locked methods; native timings exclude those separately measured copies. The optional phase-2 research API can alias these surfaces into MLX without
a copy, as described below. Serving integration remains conditional on measured
gain and the identity and quality gates.

The CPU MIL builder supports fp16 and symmetric per-channel int8 weights, with
`up * 2**h_exp` and `down * 2**-h_exp` to reduce intermediate underflow. This does
not establish bit identity with MLX bf16 arithmetic. Int8 introduces additional
weight quantization. Neither mode is approved for serving from a microbenchmark.

Reproduce the pilot with `scripts/research/anenative_pilot.sh` and the same-weight
comparison with `scripts/research/anenative_micro.sh` under the GPU queue. The
latter emits JSONL with a final `complete: true` only after all cells pass their
finite/reference checks. It records GPU FFN, native evaluate, host copies, Core ML
predict, first compile/load, and relative L2 error, with interleaved arms.
Core ML's `CPU_AND_NE` permits CPU fallback; native `_ANEClient` evaluation
establishes the device path. A paired timing receipt is required before drawing
split/concurrency conclusions. Unmeasured speedups are not product claims.

Source provenance: Splash 1.4.0, Apache-2.0, pinned in `vendor.json` and credited
in `THIRD_PARTY_NOTICES.md`.

The constant-int8 builder uses `constexpr_blockwise_shift_scale` so weight
dequantization is not an extra runtime tensor multiply. Minimal `x*2` programs
measure native evaluate/event cost separately from a 64-channel FFN. The
interference harness retains metrics and digests, strips prompt/completion text,
and validates every cold row's cache state and the actually engaged DFlash mode.
Its cyclic layer load records one-second intervals so ANE rate during the GPU
decode window can be distinguished from model loading or GPU prefill.

A phase-2 prototype can build the same library against an explicitly supplied
installed MLX include/lib directory. `try_alias` uses `from_dlpack(copy=False)`
and retains a separate native reference in the DLPack owner's lifetime, so closing
the Python session cannot free an alias still used by a GPU graph. Submission
signals a Metal shared event after the producer, and `wait_mlx` inserts the
consumer's device wait. Completion is validated after the final consumer eval.
An independent two-second watchdog starts when GPU-ready is signaled; a failure
releases GPU waits and retires the native service. Unreported requests keep their
storage until they settle. These are research APIs: no engine integration or
within-version model identity/quality qualification is implied.

## Small embedding and rerank models (native programs, no Core ML)

`python/yunshu_engine/ane/` also holds MIL builders for whole transformer layers, built on the same runtime and the same `Blob` /
surface helpers: `encoder_program.py` (BERT / XLM-R / Whisper encoder layers: LayerNorm, multi-head attention with a mask input,
tanh-GELU) and `qwen3_program.py` (Qwen3 decoder layers: RMSNorm with an fp16 pre-scale, per-head q/k RMSNorm, RoPE with the cos / sin
tables as inputs, GQA through replicated k/v projection rows, a packed block-diagonal causal mask, SwiGLU). `small_models.py` runs them:

- sequences are packed into fixed buckets (128 / 256 / 512 tokens, several sequences per call, a block-diagonal mask keeps them apart),
  so one pass over the weights serves many sequences; the weights are constants of the compiled program (resident after the first call),
  each call streams them from DRAM once;
- everything that is not a big matmul (embedding lookup, the first LayerNorm, the final norm, pooling, the classifier head) runs on the CPU
  in fp32; the device runs fp16, so every output is lossy against the GPU path and the placements below are options, never defaults;
- RMSNorm pre-scales are calibrated per layer and per norm site on the host (an activation stream with a 6000-sized outlier channel and
  layer-0 inputs of 0.05 cannot share one fp16 scale; the int8 weight option exists for half the weight bytes and costs accuracy in the
  last layers, so it is off).

`YUNSHU_AUX_PLACEMENT=rerank=ane` runs bge-reranker (XLM-R) and Qwen3-Reranker checkpoints this way and `embedding=ane` runs BERT /
XLM-R sentence encoders and Qwen3-Embedding (a checkpoint without a native program keeps the GPU with a typed reason in the log).
The old Core ML embedding path is gone: Core ML is not used anywhere for the Neural Engine.

Two device facts worth knowing when writing programs: the runtime binds input surfaces in the **alphabetical order of the argument
names** (a program whose names sort differently from its intended order runs, silently wrong whenever two inputs share a shape, and fails
to start otherwise), and a program must not contain operations whose results are never used.
