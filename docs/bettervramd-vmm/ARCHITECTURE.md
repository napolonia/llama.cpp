# Custom betterVRAMd VMM architecture

**Scope:** the custom llama.cpp fork's model-weight memory lifecycle and the private worker integration used by betterVRAMd.

## 1. Ownership model

The llama.cpp worker is the sole owner of its model, contexts, CUDA allocations, server slots, and MTMD state.

betterVRAMd owns the external policy: when to request sleep/wake, which model to prepare, request scheduling, resource admission, worker supervision, and full-unload recovery.

The Python manager must not manipulate CUDA VMM allocations directly. It sends commands over the private worker IPC channel and trusts only a successful worker response that satisfies the lifecycle contract.

## 2. Custom CUDA VMM model-weight buffers

The custom allocator is separate from llama.cpp's ordinary temporary CUDA allocator pool.

Each custom VMM weight buffer tracks:

- Physical CUDA device.
- Reserved virtual address.
- Logical buffer size and allocation-granularity-rounded mapping size.
- Temporary pageable-RAM backup and its exact logical size.
- Mapping, sleep, prepare, failure, and orphan-cleanup state.

The physical allocation handle is temporary. Once mapped successfully, the handle can be released while the mapping remains active.

### State transitions

- **Active:** physical VRAM backing is mapped at the reserved virtual address.
- **Prepared:** the logical buffer contents have been copied to pageable host RAM; the original mapping remains active so the operation can still be rolled back.
- **Sleeping:** physical backing is unmapped/released; the virtual address reservation and RAM backup remain.
- **Woken:** new physical backing is mapped at the original virtual address and contents are restored; the backup is released only after successful restoration.
- **Failed/orphaned:** cleanup or restoration could not be completed safely; ownership bookkeeping is retained.
- **Destroyed:** the VMM address reservation and any backup have been released.

VMM-reserved pointers must never be passed to cudaFree.

### Transaction rules

At model scope, sleep is a two-phase transaction:

1. Prepare every eligible buffer by synchronizing, allocating a pageable backup, and copying its logical contents.
2. Commit every prepared buffer by unmapping and releasing physical backing.
3. If any prepare or commit step fails, roll back all buffers that can be restored.
4. If rollback cannot reconcile the complete model, fail closed and quarantine the worker.

Wake restores buffers transactionally. If one buffer fails after earlier buffers were restored, the earlier buffers are reconciled back to a safe sleeping state when possible. A single bounded retry is allowed only when the failed state is explicitly classified as retryable and reconciliation succeeded. Otherwise the worker remains unusable and betterVRAMd must fully unload it.

Failed VMM destruction retains the buffer record in an orphan registry. Later VMM allocation attempts retry orphan cleanup and fail closed while earlier cleanup remains incomplete.

## 3. Buffer eligibility and placement

The initial retained model path is deliberately restrictive:

- Select model-weight buffers marked with GGML_BACKEND_BUFFER_USAGE_WEIGHTS.
- Recursively traverse multi-buffer wrappers.
- Require all non-host model-weight buffers to be eligible CUDA VMM buffers.
- Require retained GPU model weights to belong to one physical CUDA device.
- Reject unsupported mixed non-VMM GPU placements, non-CUDA GPU weights, and multi-GPU layouts rather than claiming a partial sleep succeeded.

CPU-resident model data remains in its existing placement. The implementation does not copy CPU weights into VRAM merely because inference resumes.

The VMM path uses ordinary pageable host RAM. It does not depend on pinned-memory allocation.

## 4. Resource preflight

The custom VMM layer performs host and device checks before allocating or restoring:

- Aggregate backup bytes are checked against configured maximum RAM and reserve.
- Current available host memory is checked; Linux uses MemAvailable from /proc/meminfo and Windows uses GlobalMemoryStatusEx. Unsupported host-memory query platforms fail closed.
- Wake preflight includes model-weight restoration plus the GPU context/compute allocations required after wake.
- Configured VRAM/RAM caps and minimum-free reserves remain mandatory.
- Actual CUDA allocation/mapping and context-creation operations remain authoritative because available memory can change after preflight.

The Python estimator is an initial conservative admission aid. The server-side retained-wake check has more accurate information about the already initialized context, KV, compute, output, and scheduler allocations.

## 5. Server and context lifecycle

SLEEP is executed only at an idle server transition. New work must not race with context teardown.

The main-model lifecycle:
1. Drain/serialize lifecycle work through the server queue.
2. Clear slot-local prompt/KV state and server batch/prompt-cache state.
3. Destroy the inference context while retaining the main llama_model and eligible VMM weight buffers.
4. Perform the model-level VMM backup/unmap transaction.
5. Report sleeping only after the transaction succeeds.

WAKE:
1. Check resource budgets and actual device/host availability.
2. Restore model-weight buffers at their original virtual addresses.
3. Recreate the inference context and dependent server resources.
4. Report awake only after every required step succeeds.

Failed transitions quarantine the worker. The application must fully unload the worker before normal model-load recovery; it must not continue inference against uncertain state.

The retained sleep path continues to reject configurations whose auxiliary state is not safely reconstructed, including unsupported speculative, LoRA, control-vector, backend-sampling, and decision-mode cases.

## 6. Multimodal MTMD lifecycle

A main model and its configured mmproj are one logical model.

MTMD owns resources outside the main llama_model VMM buffer collection: projector/vision/audio/generation model objects, backend scheduler and compute buffers, modality subcontexts, and in some architectures additional llama_model instances. Server slots can also own MTMD batches, TTS state, audio streams, and realtime state.

The current implementation uses coordinated teardown/reconstruction, not MTMD-native VMM:

### Sleep

1. Confirm no active inference, stream, audio, or realtime operation references MTMD.
2. Clear and destroy slot-local multimodal batches, TTS state, audio streams, and realtime state while their contexts are valid.
3. Clear batch and prompt-cache state.
4. Free the complete mtmd_context, releasing projector weights, auxiliary models, scheduler, and compute allocations.
5. Release the main inference context.
6. Perform the main-model VMM weight backup/unmap transaction.
7. Report the logical model asleep only after the complete sequence succeeds.

### Wake

1. Restore main-model VMM weights and recreate the main inference context.
2. Reinitialize MTMD from the original mmproj path and parameters.
3. Rediscover multimodal capabilities and rebuild server slots.
4. Report awake only after both main and MTMD state are ready.

Projector/MTMD weights are reloaded from their source file on every wake; they are not backed up to pageable RAM through custom VMM. A projector reconstruction failure leaves the worker quarantined and inference blocked until full unload/reload.

## 7. Ordinary CUDA allocator pool isolation

GGML_CUDA_NO_POOL_VMM is an opt-in compatibility option:

- Default OFF preserves the existing ordinary CUDA VMM allocator-pool selection.
- When ON, temporary allocations use the legacy cudaMalloc-based pool.
- The custom model-weight VMM implementation remains enabled when GGML_USE_VMM is enabled.
- The broad GGML_CUDA_NO_VMM option remains different: it disables all CUDA VMM behavior, including the custom weight lifecycle.

Do not use the broad opt-out as a workaround when the requirement is only to isolate the ordinary temporary pool.

## 8. Private worker IPC

Managed betterVRAMd workers use an inherited-descriptor AF_UNIX protocol rather than an HTTP listener.

- A command socket carries versioned, length-prefixed JSON requests, responses, and correlated streaming chunk events.
- A separate control socket carries an unsigned 64-bit request ID for cooperative cancellation.
- Only one command is outstanding at a time.
- The worker sends a ready event only after model/context startup and task-loop readiness.
- A command timeout or protocol failure makes worker state uncertain; betterVRAMd quarantines and shuts down the worker.
- Standalone llama-server HTTP mode remains available outside managed private-worker mode.

See [the betterVRAMd IPC contract](https://github.com/napolonia/betterVRAMd/blob/vmm-sleep-wake/docs/worker-ipc.md).

## 9. Estimate-only MMProj reporting

The custom llama-fit-params path can print the ordinary main-model memory breakdown plus aggregate MMProj memory totals by backend device.

The MMProj row is an aggregate projector/MTMD footprint; it is not split into model/context/compute columns. The estimate-only helper must mirror the worker's projector placement policy. A missing projector row is unknown, not zero.

The server also emits phase-labelled device-wide free/used/total memory samples around MTMD release, main-context release, VMM unmap, main-model/context restoration, and MTMD reconstruction. MTMD teardown/reconstruction durations are logged separately. These are diagnostic snapshots: they cannot attribute exact allocations to MTMD, exclude other processes, or replace allocator-level instrumentation. Compare adjacent phases under controlled GPU activity and treat the deltas as approximate.
