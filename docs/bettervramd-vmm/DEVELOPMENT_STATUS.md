# Custom VMM development status

**Snapshot:** 2026-12-05  
**Branch:** bettervramd-vmm  
**Source baseline reviewed:** bbf374e1cf2be8db667c0512169a7010a30b56b3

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
| Private IPC worker mode | Implemented and build-verified | Inherited AF_UNIX command/cancellation descriptors; no managed worker HTTP listener. |
| IPC stream events/cancellation | Implemented | Correlated chunk events; independent request-ID cancellation channel. |
| GGML_CUDA_NO_POOL_VMM | Source implemented; validation partial | Legacy temporary pool can be selected without disabling custom weight VMM. |
| MMProj estimate-only reporting | Source implemented | Aggregate MMProj totals printed by backend device in fit-print mode. |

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

### Multimodal hardware result

A Qwen3.5-4B model with its matching BF16 mmproj was tested on a GTX 1050 under WSL2.

Observed:
- The preflight included the projector and selected 8 GPU layers.
- GPU use reached about 2003 MiB while model/projector allocations were resident.
- The automatic post-inference SLEEP completed; a later measurement showed about 45 MiB.
- WAKE completed and GPU use returned to about 2003 MiB.

Not accepted:
- The first image request returned completion tokens but empty text.
- The post-WAKE image request did not produce a recorded completion and the server exited unexpectedly.
- WSL DXG logs showed GPU virtual-address reservation/query errors; later GPU diagnostic calls blocked.
- The samples were not tightly bracketed around the SLEEP boundary, so they are indicative rather than a precise allocation delta.
- Image inference after WAKE, repeated cycles, and insufficient-VRAM recovery remain unverified.

### GGML_CUDA_NO_POOL_VMM

- With GGML_CUDA_NO_POOL_VMM=ON and GGML_CUDA_NO_VMM=OFF, the production ordinary CUDA allocator and custom VMM source objects compiled.
- test-cuda-vmm-fault compiled and linked.
- Running that test blocked in uninterruptible WSL DXG I/O. No runtime test pass is claimed for this configuration.
- A complete llama-server relink with the option and subsequent hardware validation remain pending.

### MMProj estimate-only

- Source changes add aggregate MMProj per-device output to llama-fit-params estimate-only mode.
- Python parsing exposes combined llama.cpp totals and projector-only RAM/VRAM subtotals.
- Mock tests were authored but their execution is not recorded.
- A current build of llama-fit-params and a Qwen3.5 + mmproj estimate-only invocation remain pending.

## Current limitations

1. Multimodal post-WAKE image inference is not accepted.
2. MTMD projector/auxiliary weights are reloaded from disk on wake, not preserved through custom VMM.
3. GGML_CUDA_NO_POOL_VMM still needs a complete server relink and CUDA validation.
4. The current WSL GPU-PV/DXG failure must be resolved before further CUDA acceptance attempts.
5. MMProj estimate-only changes need mock/build/command validation.
6. The retained sleep path remains restricted for configurations whose auxiliary state is not safely reconstructed.
