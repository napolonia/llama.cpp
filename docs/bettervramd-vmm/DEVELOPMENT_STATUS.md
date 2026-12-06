# Custom VMM development status

**Snapshot:** 2026-12-06  
**Branch:** bettervramd-vmm  
**Source baseline reviewed:** a9341bc3c4c47f10eebe9f5540d78ca6147043ce

## Implementation status

| Area | Status | Notes |
| --- | --- | --- |
| Per-buffer CUDA VMM model-weight allocation | Implemented | Separate from ordinary temporary allocator pool; preserves reserved virtual address. |
| Pageable-RAM backup and VMM unmap | Implemented | Uses exact logical buffer contents and allocation-granularity-aware mappings. |
| Transactional sleep/rollback | Implemented | Prepare/commit/rollback across model buffers. |
| Transactional wake/reconciliation | Implemented | Restores prior buffers to safe sleeping state when possible; bounded retry only for classified safe failures. |
| Orphaned resource cleanup | Implemented | Failed destruction remains tracked and blocks unsafe new allocations until cleanup succeeds. |
| Model buffer discovery | Implemented | Recursively selects eligible WEIGHTS buffers; unsupported/mixed GPU placement fails closed. |
| Context/server reconstruction | Implemented | Context, slots, batch and prompt-cache state are rebuilt before reporting awake. |
| Multimodal MTMD sleep/wake | Implemented in source | Destroys MTMD state on sleep and reloads from mmproj on wake; not MTMD-native VMM. |
| Phase-separated MTMD memory diagnostics | Implemented in source; build/runtime validation pending | Device-wide free/used/total VRAM snapshots bracket MTMD release, main-context release, main-model VMM unmap, main-model/context restoration, and MTMD reconstruction. MTMD teardown/reconstruction durations are logged. Samples are approximate device-wide deltas, not allocation-level attribution. |
| Private IPC worker mode | Implemented and build-verified | Inherited AF_UNIX command/cancellation descriptors; no managed worker HTTP listener. |
| IPC stream events/cancellation | Implemented | Correlated chunk events; independent request-ID cancellation channel. |
| GGML_CUDA_NO_POOL_VMM | Source implemented; validation partial | Legacy temporary pool can be selected without disabling custom weight VMM. |
| MMProj estimate-only reporting | Implemented; build- and estimate-verified | Aggregate MMProj totals printed by backend device in fit-print mode. CPU-backed/null-device compute entries are normalized and combined into one Host row; fit-params accepts the worker-matching --no-kv-unified option. betterVRAMd now presents these rows as aggregate MTMD/projector totals rather than main-model weights/context/compute. |
| Chat-template reasoning capability discovery | Implemented; build-verified; automated tests passed | `common_chat_templates` computes separate reasoning-channel and per-request thinking-toggle flags; they are serialized in `chat_template_caps` returned by /props and private worker IPC props. `test-chat-template` passes switchable, fixed-mode, and non-reasoning cases. Custom CUDA llama-server also builds; live model behavior remains pending. |

## Verification record

### Low-level VMM

Recorded passing test runs include:

- test-model-vmm-transaction — model-level prepare/commit/rollback/wake transaction scenarios.
- test-cuda-vmm-fault — injected CUDA/VMM allocation, mapping, backup, restore, synchronization, context, and destruction failures.
- Earlier low-level CUDA VMM buffer transition tests were also recorded as passing.

These tests exercise VMM buffer/transaction logic; they do not prove complete model/server lifecycle acceptance.

### Server and private IPC

- Custom CUDA llama-server build succeeded with CUDA 12.6 and compute capability 6.1 at the recorded build milestone.
- test-server-component built and passed after the coordinated MTMD teardown/reconstruction changes.
- A Qwen2.5-0.5B text-model smoke test through betterVRAMd exercised private IPC template formatting, tokenization, completion, SLEEP, same-process WAKE, a second completion, another SLEEP, and graceful shutdown.
- The worker process was retained across sleep/wake. Worker logs confirmed VMM backup/unmap and context reconstruction. Shutdown reaped the process group and GPU memory returned to 0 MiB.
- No benchmark or stress test was run.

### Chat-template reasoning capability discovery — 2026-12-06

- Rebuilt `test-chat-template` and the complete `llama-server` target from branch `bettervramd-vmm` at `e21f560` with CUDA 12.6 / SM 6.1.
- `test-chat-template` passed its automated suite, including capability detection for switchable, fixed reasoning-channel, and non-reasoning templates.
- The synthetic reasoning templates explicitly render the assistant `reasoning_content` field. This is required for the autoparser to observe a separate reasoning channel; the earlier fixture only emitted a static `<think>` marker and did not model the actual message contract.
- Capability detection and the server build are verified. No model was loaded and no live inference or browser toggle acceptance was performed.

### Multimodal hardware result

A Qwen3.5-4B model with its matching BF16 mmproj was tested on a GTX 1050 under WSL2.

Observed on 2026-12-06 for Qwen3.5-4B-Uncensored-HauhauCS-Aggressive Q4_K_M plus its matching BF16 mmproj on a GTX 1050 under WSL2:
- Fresh-load image inference completed successfully.
- Repeated image inference after SLEEP 2.0 / WAKE completed successfully; worker logs confirmed the BF16 mmproj was reloaded from its configured path.
- With 15 GPU layers, device-wide usage was approximately 2,477 MiB awake and 45 MiB while retained sleeping; explicit unload returned reported GPU use to 0 MiB.
- A low-budget image request was rejected with HTTP 409 before worker startup and 0 MiB GPU use; restoring the session budget allowed inference again.
- These results supersede the earlier failed image/post-WAKE attempt for this tested model/build/configuration. They do not prove projector reconstruction failure/quarantine recovery.

The new phase-labelled memory instrumentation has not yet been built or exercised. Its device-wide snapshots should be captured with unrelated GPU activity controlled; they remain approximate deltas, not per-allocation measurements.

### GGML_CUDA_NO_POOL_VMM

- With GGML_CUDA_NO_POOL_VMM=ON and GGML_CUDA_NO_VMM=OFF, the production ordinary CUDA allocator and custom VMM source objects compiled.
- test-cuda-vmm-fault compiled and linked.
- Running that test blocked in uninterruptible WSL DXG I/O. No runtime test pass is claimed for this configuration.
- A complete llama-server relink with the option and subsequent hardware validation remain pending.

### MMProj estimate-only

- `llama-fit-params` built successfully from source baseline `1c6ef85` using CUDA 12.6 / SM 6.1; at that estimate-validation milestone only the fit-params target was built. The complete llama-server target was subsequently built on 2026-12-06.
- A Qwen3.5-4B Q4_K_M + BF16 mmproj estimate-only invocation completed with 8 GPU layers and with zero GPU layers. The Python estimator consumed both outputs successfully.
- With 8 GPU layers, the estimate reported main-model totals of 1,489 MiB on CUDA0 and 2,226 MiB on Host, plus 867 MiB MMProj on CUDA0 and 24 MiB on Host.
- With zero GPU layers, model weights were estimated on Host and projector offload was disabled: 867 MiB MMProj on Host and 0 MiB projector VRAM. The main-model estimate still reported 1,002 MiB CUDA compute memory despite zero GPU layers; this is part of the current llama.cpp device/compute behavior and must not be mistaken for GPU-resident model weights.
- The CPU-only projector estimate initially exposed a null CPU compute-device key; fit-params now maps null/CPU/host-backed entries to Host and aggregates them, avoiding a null-device assertion.
- The `--no-kv-unified` option is now accepted by fit-params so the helper can match the worker context configuration.
- The betterVRAMd estimator mock suite passed all 13 tests, including CPU-only projector placement and missing projector rows remaining unknown rather than zero. No server, model weights, or inference were started.

## Current limitations

1. Multimodal post-WAKE image inference is runtime-verified for the tested Qwen3.5 + BF16 mmproj pair; actual projector reconstruction failure/quarantine recovery remains pending.
2. MTMD projector/auxiliary weights are reloaded from disk on wake, not preserved through custom VMM.
3. GGML_CUDA_NO_POOL_VMM still needs a complete server relink and CUDA validation.
4. The current WSL GPU-PV/DXG failure must be resolved before further CUDA acceptance attempts.
5. The supplementary MMProj estimate is build- and estimate-verified; its no-allocation results remain estimates and do not replace runtime accounting. Phase-separated device-wide MTMD memory diagnostics are implemented in source but still require a complete server build and controlled runtime capture.
6. The retained sleep path remains restricted for configurations whose auxiliary state is not safely reconstructed.
7. Chat-template capability discovery and the complete CUDA llama-server build are verified; live model/template behavior and browser toggle acceptance remain pending.
