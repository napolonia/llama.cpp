#include "ggml-cuda-vmm.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>
#include <limits>
#include <vector>

static bool check_state(
        const ggml_cuda_vmm_buffer * buffer,
        bool mapped,
        bool sleeping,
        bool prepared,
        bool failed,
        bool has_backup,
        bool handle_valid,
        bool retryable,
        const char * message) {
    ggml_cuda_vmm_test_state state = {};
    if (!ggml_cuda_vmm_test_get_state(buffer, &state) ||
        state.mapped != mapped ||
        state.sleeping != sleeping ||
        state.prepared != prepared ||
        state.failed != failed ||
        state.has_backup != has_backup ||
        state.handle_valid != handle_valid ||
        ggml_cuda_vmm_buffer_wake_retryable(buffer) != retryable) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        return false;
    }
    return true;
}

static bool check_contents(void * device_ptr, const std::vector<uint8_t> & expected) {
    std::vector<uint8_t> actual(expected.size());
    if (cudaMemcpy(actual.data(), device_ptr, actual.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
        actual != expected) {
        std::fprintf(stderr, "FAIL: VMM buffer contents changed\n");
        return false;
    }
    return true;
}

static bool expect_retryable_wake_failure(
        ggml_cuda_vmm_buffer * buffer,
        ggml_cuda_vmm_test_operation operation,
        const char * message) {
    ggml_cuda_vmm_test_reset();
    ggml_cuda_vmm_test_fail_next(operation);
    if (ggml_cuda_vmm_buffer_wake(buffer) ||
        !check_state(buffer, false, true, false, false, true, false, true, message)) {
        return false;
    }
    ggml_cuda_vmm_test_reset();
    return ggml_cuda_vmm_buffer_wake(buffer);
}

int main() {
    if (!ggml_cuda_vmm_is_supported(0)) {
        std::fprintf(stderr, "SKIP: CUDA device 0 does not support VMM\n");
        return 77;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: unable to select CUDA device 0\n");
        return 1;
    }

    constexpr size_t size = 64 * 1024;

    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CU_DEVICE_GET_ATTRIBUTE);
    if (ggml_cuda_vmm_is_supported(0)) {
        std::fprintf(stderr, "FAIL: injected VMM capability-query failure was ignored\n");
        return 1;
    }
    ggml_cuda_vmm_test_reset();

    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CUDA_MEM_GET_INFO);
    if (ggml_cuda_vmm_can_restore(
            0, 1, 1, 0, std::numeric_limits<size_t>::max(), 0)) {
        std::fprintf(stderr, "FAIL: injected VRAM preflight failure was ignored\n");
        return 1;
    }
    ggml_cuda_vmm_test_reset();

    // Creation failures must release any resources acquired earlier in the path.
    const ggml_cuda_vmm_test_operation create_failures[] = {
        GGML_CUDA_VMM_TEST_CUDA_SET_DEVICE,
        GGML_CUDA_VMM_TEST_CU_INIT,
        GGML_CUDA_VMM_TEST_CU_DEVICE_GET,
        GGML_CUDA_VMM_TEST_CU_MEM_GET_ALLOCATION_GRANULARITY,
        GGML_CUDA_VMM_TEST_CU_MEM_ADDRESS_RESERVE,
        GGML_CUDA_VMM_TEST_CU_MEM_CREATE,
        GGML_CUDA_VMM_TEST_CU_MEM_MAP,
        GGML_CUDA_VMM_TEST_CU_MEM_SET_ACCESS,
    };
    for (const auto operation : create_failures) {
        ggml_cuda_vmm_test_reset();
        ggml_cuda_vmm_test_fail_next(operation);
        if (ggml_cuda_vmm_buffer_create(0, size) != nullptr) {
            std::fprintf(stderr, "FAIL: injected VMM creation failure was ignored\n");
            return 1;
        }
    }
    ggml_cuda_vmm_test_reset();

    ggml_cuda_vmm_buffer * orphan = nullptr;
    ggml_cuda_vmm_test_state orphan_state = {};
    ggml_cuda_vmm_buffer * buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!buffer) {
        std::fprintf(stderr, "FAIL: unable to create CUDA VMM buffer\n");
        return 1;
    }

    auto fail = [&](const char * message) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ggml_cuda_vmm_test_reset();
        ggml_cuda_vmm_buffer_destroy(buffer);
        return 1;
    };

    void * const original_ptr = ggml_cuda_vmm_buffer_get_ptr(buffer);
    std::vector<uint8_t> expected(size);
    for (size_t i = 0; i < size; ++i) {
        expected[i] = static_cast<uint8_t>((i * 37 + 11) & 0xff);
    }
    if (!original_ptr ||
        cudaMemcpy(original_ptr, expected.data(), size, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        return fail("unable to initialize VMM buffer");
    }

    // Backup allocation, pre-copy synchronization and device-to-host copy failures
    // must leave the original mapping intact and the buffer unprepared.
    const ggml_cuda_vmm_test_operation prepare_failures[] = {
        GGML_CUDA_VMM_TEST_HOST_ALLOC,
        GGML_CUDA_VMM_TEST_CUDA_DEVICE_SYNCHRONIZE,
        GGML_CUDA_VMM_TEST_CUDA_MEMCPY,
    };
    for (const auto operation : prepare_failures) {
        ggml_cuda_vmm_test_reset();
        ggml_cuda_vmm_test_fail_next(operation);
        if (ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
            !check_state(buffer, true, false, false, false, false, false, false,
                         "prepare failure changed the awake buffer state")) {
            return fail("prepare failure did not preserve the awake state");
        }
    }

    // A failed unmap during commit leaves the prepared backup available for rollback.
    if (!ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
        !check_state(buffer, true, false, true, false, true, false, false,
                     "prepared state was not recorded")) {
        return fail("prepare did not enter the prepared state");
    }
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CU_MEM_UNMAP);
    if (ggml_cuda_vmm_buffer_commit_sleep(buffer) ||
        !check_state(buffer, true, false, true, false, true, false, false,
                     "failed commit did not retain the prepared mapping") ||
        !ggml_cuda_vmm_buffer_rollback_sleep(buffer) ||
        !check_state(buffer, true, false, false, false, false, false, false,
                     "rollback after failed commit did not clear the backup")) {
        return fail("commit failure rollback failed");
    }

    // Each restore failure must retain the host backup and remain safely retryable.
    if (!ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
        !ggml_cuda_vmm_buffer_commit_sleep(buffer) ||
        !check_state(buffer, false, true, false, false, true, false, true,
                     "committed sleep state was not recorded")) {
        return fail("unable to commit buffer to sleep");
    }
    const ggml_cuda_vmm_test_operation wake_failures[] = {
        GGML_CUDA_VMM_TEST_CU_MEM_CREATE,
        GGML_CUDA_VMM_TEST_CU_MEM_MAP,
        GGML_CUDA_VMM_TEST_CU_MEM_SET_ACCESS,
        GGML_CUDA_VMM_TEST_CUDA_MEMCPY,
        GGML_CUDA_VMM_TEST_CUDA_DEVICE_SYNCHRONIZE,
    };
    for (const auto operation : wake_failures) {
        if (!expect_retryable_wake_failure(buffer, operation,
                                           "failed wake lost retryable sleeping state")) {
            return fail("wake failure did not preserve retryability");
        }
        if (ggml_cuda_vmm_buffer_get_ptr(buffer) != original_ptr ||
            !check_contents(original_ptr, expected)) {
            return fail("successful retry did not preserve VA or contents");
        }
        if (!ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
            !ggml_cuda_vmm_buffer_commit_sleep(buffer)) {
            return fail("unable to return buffer to sleeping state between injections");
        }
    }

    // Failure to release a restored physical handle is non-retryable. Destruction
    // must still unmap and release the retained resources.
    // The final retry in the loop leaves the buffer sleeping again.
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CU_MEM_RELEASE);
    if (ggml_cuda_vmm_buffer_wake(buffer) ||
        !check_state(buffer, true, true, false, true, true, true, false,
                     "handle-release failure was not marked non-retryable") ||
        !ggml_cuda_vmm_buffer_destroy(buffer)) {
        std::fprintf(stderr, "FAIL: failed handle release was not safely destroyable\n");
        return 1;
    }
    buffer = nullptr;

    // If restore fails and the compensating unmap also fails, retain the mapped
    // handle and mark the buffer non-retryable until destruction reconciles it.
    ggml_cuda_vmm_buffer * cleanup_buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!cleanup_buffer ||
        !ggml_cuda_vmm_buffer_prepare_sleep(cleanup_buffer) ||
        !ggml_cuda_vmm_buffer_commit_sleep(cleanup_buffer)) {
        std::fprintf(stderr, "FAIL: unable to prepare restore-cleanup failure case\n");
        return 1;
    }
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CUDA_MEMCPY);
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CU_MEM_UNMAP);
    if (ggml_cuda_vmm_buffer_wake(cleanup_buffer) ||
        !check_state(cleanup_buffer, true, true, false, true, true, true, false,
                     "failed restore cleanup did not retain CUDA resource bookkeeping") ||
        !ggml_cuda_vmm_buffer_destroy(cleanup_buffer)) {
        std::fprintf(stderr, "FAIL: failed restore cleanup was not safely destroyable\n");
        return 1;
    }

    // Exercise the primary-context fallback used when cudaSetDevice fails.
    buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!buffer) {
        std::fprintf(stderr, "FAIL: unable to create cleanup-context fallback case\n");
        return 1;
    }
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CUDA_SET_DEVICE);
    if (!ggml_cuda_vmm_buffer_destroy(buffer)) {
        std::fprintf(stderr, "FAIL: primary-context cleanup fallback failed\n");
        return 1;
    }
    buffer = nullptr;

    // Pop/release failures are logged while retaining the primary-context
    // reference that may still be current; VMM resources must still be gone.
    const ggml_cuda_vmm_test_operation context_release_failures[] = {
        GGML_CUDA_VMM_TEST_CU_DEVICE_PRIMARY_CTX_RELEASE,
    };
    for (const auto operation : context_release_failures) {
        buffer = ggml_cuda_vmm_buffer_create(0, size);
        if (!buffer) {
            std::fprintf(stderr, "FAIL: unable to create context-release failure case\n");
            return 1;
        }
        ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CUDA_SET_DEVICE);
        ggml_cuda_vmm_test_fail_next(operation);
        if (!ggml_cuda_vmm_buffer_destroy(buffer)) {
            std::fprintf(stderr, "FAIL: VMM cleanup failed after context-release error\n");
            return 1;
        }
        buffer = nullptr;
    }

    // A failed primary-context retain leaves the buffer on the orphan list.
    orphan = ggml_cuda_vmm_buffer_create(0, size);
    if (!orphan) {
        std::fprintf(stderr, "FAIL: unable to create context-retain orphan case\n");
        return 1;
    }
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CUDA_SET_DEVICE);
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CU_DEVICE_PRIMARY_CTX_RETAIN);
    if (ggml_cuda_vmm_buffer_destroy(orphan) ||
        !ggml_cuda_vmm_test_get_state(orphan, &orphan_state) ||
        !orphan_state.orphaned || !orphan_state.mapped) {
        std::fprintf(stderr, "FAIL: context-retain failure lost cleanup bookkeeping\n");
        return 1;
    }
    buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!buffer || !ggml_cuda_vmm_buffer_destroy(buffer)) {
        std::fprintf(stderr, "FAIL: context-retain orphan cleanup retry failed\n");
        return 1;
    }
    buffer = nullptr;

    // A failed context push must preserve the resource record for a later retry.
    orphan = ggml_cuda_vmm_buffer_create(0, size);
    if (!orphan) {
        std::fprintf(stderr, "FAIL: unable to create context-push orphan case\n");
        return 1;
    }
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CUDA_SET_DEVICE);
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CU_CTX_PUSH_CURRENT);
    if (ggml_cuda_vmm_buffer_destroy(orphan) ||
        !ggml_cuda_vmm_test_get_state(orphan, &orphan_state) ||
        !orphan_state.orphaned || !orphan_state.mapped) {
        std::fprintf(stderr, "FAIL: context-push failure lost cleanup bookkeeping\n");
        return 1;
    }
    buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!buffer || !ggml_cuda_vmm_buffer_destroy(buffer)) {
        std::fprintf(stderr, "FAIL: context-push orphan cleanup retry failed\n");
        return 1;
    }
    buffer = nullptr;

    // Destruction failures retain an orphan record. The next allocation retries
    // cleanup before reserving another virtual address.
    orphan = ggml_cuda_vmm_buffer_create(0, size);
    if (!orphan) {
        std::fprintf(stderr, "FAIL: unable to create unmap-orphan test buffer\n");
        return 1;
    }
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CU_MEM_UNMAP);
    if (ggml_cuda_vmm_buffer_destroy(orphan)) {
        std::fprintf(stderr, "FAIL: injected unmap failure did not retain the buffer\n");
        return 1;
    }
    if (!ggml_cuda_vmm_test_get_state(orphan, &orphan_state) ||
        !orphan_state.orphaned || !orphan_state.mapped) {
        std::fprintf(stderr, "FAIL: failed unmap was not retained on the orphan list\n");
        return 1;
    }
    buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!buffer || !ggml_cuda_vmm_buffer_destroy(buffer)) {
        std::fprintf(stderr, "FAIL: orphan cleanup was not retried before allocation\n");
        return 1;
    }
    buffer = nullptr;

    orphan = ggml_cuda_vmm_buffer_create(0, size);
    if (!orphan) {
        std::fprintf(stderr, "FAIL: unable to create address-free orphan test buffer\n");
        return 1;
    }
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CU_MEM_ADDRESS_FREE);
    if (ggml_cuda_vmm_buffer_destroy(orphan) ||
        !ggml_cuda_vmm_test_get_state(orphan, &orphan_state) ||
        !orphan_state.orphaned || orphan_state.mapped) {
        std::fprintf(stderr, "FAIL: failed VA release was not retained for cleanup\n");
        return 1;
    }
    buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!buffer || !ggml_cuda_vmm_buffer_destroy(buffer)) {
        std::fprintf(stderr, "FAIL: VA orphan cleanup was not retried before allocation\n");
        return 1;
    }

    // Pop failure can leave the retained primary context current on this
    // thread. Run it last so it cannot affect subsequent CUDA test cases.
    buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!buffer) {
        std::fprintf(stderr, "FAIL: unable to create context-pop failure case\n");
        return 1;
    }
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CUDA_SET_DEVICE);
    ggml_cuda_vmm_test_fail_next(GGML_CUDA_VMM_TEST_CU_CTX_POP_CURRENT);
    if (!ggml_cuda_vmm_buffer_destroy(buffer)) {
        std::fprintf(stderr, "FAIL: VMM cleanup failed after context-pop error\n");
        return 1;
    }
    buffer = nullptr;

    std::fprintf(stderr, "PASS: CUDA VMM injected failures preserve state and cleanup bookkeeping\n");
    return 0;
}
