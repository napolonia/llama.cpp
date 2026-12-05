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
