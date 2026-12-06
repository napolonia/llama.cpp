# Custom VMM development log

This is the condensed history of the custom llama.cpp work for betterVRAMd. Current maturity and test boundaries belong in DEVELOPMENT_STATUS.md.

## 2026-11-30 — Feasibility and design

- Established the requirement to preserve GPU-resident model weights in ordinary RAM while releasing physical VRAM backing.
- Verified CUDA VMM support on the GTX 1050 target environment and inspected llama.cpp's CUDA model-buffer and context ownership.
- Chose a separate per-buffer VMM mechanism rather than repurposing the ordinary scratch allocator pool.

## 2026-12-02 — VMM buffer and model transaction

- Added custom VMM buffer allocation, pageable-RAM backup, mapping/unmapping, wake restore, and state-aware destruction.
- Added recursive model-weight buffer collection and model-level prepare/commit/rollback/wake coordination.
- Added context destruction/recreation support and began integrating the server idle lifecycle.
- Strengthened partial failure cleanup and fail-closed handling.

## 2026-12-03 — Resource accounting and recovery

- Added aggregate host backup preflight and configured RAM/reserve checks.
- Expanded wake preflight to include model weights and context/compute requirements against configured VRAM and free-memory reserves.
- Added bounded retry classification, partial wake reconciliation, and orphaned VMM resource tracking.
- Recorded passing model-transaction and CUDA VMM fault-injection tests.

## 2026-12-04 — Lifecycle and ownership hardening

- Reviewed server context, slot, batch, prompt-cache, and process ownership.
- Tightened cleanup ordering so context-bound state is released before model ownership.
- Added/expanded failure-path tests for process cleanup, retry, and resource retention.

## 2026-12-05 — Private IPC and text runtime

- Added the native inherited-descriptor IPC dispatcher and a separate cancellation-control descriptor.
- Managed worker mode skips the HTTP listener; standalone HTTP mode remains available.
- Added command framing, readiness event, streaming chunk events, and request-ID cancellation.
- The custom CUDA llama-server built for SM 6.1.
- A Qwen2.5-0.5B text smoke test exercised structured completion, sleep/wake reuse of the same process, and graceful shutdown. GPU memory returned to 0 MiB after shutdown.

## 2026-12-05 — Unified multimodal lifecycle

- Added ordered slot/MTMD teardown before main-model sleep.
- On wake, restored the main model/context and reinitialized MTMD from the original mmproj path before reporting awake.
- The projector is released and reloaded on wake; it is not custom-VMM-backed.
- The server component regression test passed after the implementation.
- A live Qwen3.5 + mmproj run observed sleep reclamation and wake allocation restoration, but image inference did not complete successfully after wake. Hardware acceptance remains incomplete.

## 2026-12-05 — CUDA pool isolation

- Added GGML_CUDA_NO_POOL_VMM to select the legacy temporary CUDA pool while retaining custom model-weight VMM.
- Production CUDA source objects compiled with the option, and the fault test linked.
- The test run blocked in uninterruptible WSL DXG I/O; no test pass is claimed. Full server relink and hardware validation remain pending.

## 2026-12-05 — Estimate-only projector breakdown

- Added aggregate MMProj per-device totals to llama-fit-params estimate-only output.
- Added betterVRAMd parsing for combined and projector-only totals, preserving unknown projector output as unavailable rather than zero.
- Mock tests, a current build, and a controlled estimate-only invocation remain pending.


## 2026-12-05 — MMProj estimate validation and CPU placement fix

- Built `llama-fit-params` from the synchronized `bettervramd-vmm` branch with CUDA 12.6 and SM 6.1. The target build succeeded; llama-server was not rebuilt.
- Ran estimate-only Qwen3.5-4B Q4_K_M + matching BF16 mmproj measurements at 8 GPU layers and at zero GPU layers. The no-allocation path reads model metadata and computes memory estimates; it does not allocate model/projector tensor weights or run inference.
- The CPU projector path initially hit a null-device assertion because MTMD represents CPU compute with a null backend-device key. Updated fit-params to normalize null and CPU-backed entries to Host and aggregate them into one Host row.
- Exposed `--kv-unified` / `--no-kv-unified` to the fit-params example so the supplementary estimator can pass the same context setting as the managed worker.
- Rebuilt the target and verified the Python estimator end-to-end: with 8 GPU layers it reported 867 MiB projector VRAM plus 24 MiB projector Host; with zero GPU layers it reported 867 MiB projector Host and 0 MiB projector VRAM.
- The zero-layer main-model estimate still reported 1,002 MiB CUDA compute memory, although model weights were all estimated on Host. This distinction is recorded rather than treating zero GPU layers as zero VRAM usage.
- All 13 `tests/test_llama_estimator.py` tests passed, including missing projector rows remaining unknown rather than zero.

## 2026-12-05 — Reasoning capability discovery

- Added separate `supports_reasoning_channel` and `supports_thinking_toggle` fields to llama.cpp chat-template capabilities.
- Reasoning-channel support uses the template's generated chat parser. Toggle support additionally requires the enabled and disabled template applications to produce different prompts, so a template that ignores `enable_thinking` is not advertised as switchable.
- Capability values are computed once when the worker initializes its chat templates and exposed through `/props`.
- Added a private worker IPC `props` command that serves the same metadata while the worker is sleeping; capability inspection does not wake the model or allocate inference resources.
- Added automated chat-template capability cases for switchable, fixed-mode, and non-reasoning templates. Tests are authored but not executed.
- The capability fields are now consumed by betterVRAMd on `vmm-sleep-wake`: the application persists per-model metadata, validates and propagates the per-request mode, preserves reasoning/final deltas through IPC and HTTP streaming, and exposes the capability-gated browser preference and separate history output. See `napolonia/betterVRAMd/docs/ROADMAP.md`, Priority 6. These integrations are source-implemented; the authored test suites and browser/runtime acceptance listed there remain unexecuted.

## 2026-12-05 — Source review of optional CUDA pool VMM isolation

- Rechecked the CUDA pool selection path: GGML_CUDA_NO_POOL_VMM excludes only the ordinary temporary VMM pool implementation and selects the legacy temporary allocator.
- Model-weight VMM remains independently controlled by GGML_USE_VMM and the separate ggml-cuda-vmm implementation. GGML_CUDA_NO_POOL_VMM does not disable model-weight SLEEP/WAKE.
- Confirmed the top-level CMake option descriptions and compile definitions keep GGML_CUDA_NO_POOL_VMM separate from GGML_CUDA_NO_VMM. The CUDA VMM fault-test target remains enabled when model-weight VMM is enabled.
- No source change was necessary after review. The complete llama-server build and CUDA runtime acceptance remain scheduled for local validation.


## 2026-12-06 — Reasoning capability test and server build validation

- Built the full CUDA `llama-server` target and `test-chat-template` with CUDA 12.6 / SM 6.1 at source baseline `e21f560`.
- Ran `test-chat-template` successfully. The new cases verify switchable, fixed-mode, and non-reasoning templates.
- Corrected the synthetic test templates to render `message.reasoning_content` separately from `message.content`. The original fixture only emitted a literal `<think>` marker and therefore did not exercise the parser's actual reasoning-channel detection contract. No production detection logic change was needed.
- This confirms automated template capability detection and build integration only. Actual model/template behavior and browser toggle acceptance remain pending.
