#include "ggml-cuda-vmm.cuh"

#include <cstdio>

int main() {
    // This test needs a CUDA device with VMM support, but never loads a model.
    if (!ggml_cuda_vmm_is_supported(0)) {
        std::fprintf(stderr, "SKIP: CUDA device 0 does not support VMM\n");
        return 77;
    }

    constexpr size_t size = 64 * 1024;
    ggml_cuda_vmm_buffer * buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!buffer) {
        std::fprintf(stderr, "FAIL: unable to create a small CUDA VMM buffer\n");
        return 1;
    }

    auto fail = [&](const char * message) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ggml_cuda_vmm_buffer_destroy(buffer);
        return 1;
    };

    if (!ggml_cuda_vmm_buffer_get_ptr(buffer) ||
        ggml_cuda_vmm_buffer_get_mapped_size(buffer) < size ||
        ggml_cuda_vmm_buffer_is_sleeping(buffer)) {
        return fail("new buffer has invalid initial state");
    }

    if (ggml_cuda_vmm_buffer_commit_sleep(buffer)) {
        return fail("commit unexpectedly succeeded before prepare");
    }

    if (!ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
        ggml_cuda_vmm_buffer_prepare_sleep(buffer)) {
        return fail("prepare transition or duplicate-prepare rejection failed");
    }

    if (!ggml_cuda_vmm_buffer_rollback_sleep(buffer) ||
        ggml_cuda_vmm_buffer_is_sleeping(buffer)) {
        return fail("rollback of prepared buffer failed");
    }

    if (!ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
        !ggml_cuda_vmm_buffer_commit_sleep(buffer) ||
        !ggml_cuda_vmm_buffer_is_sleeping(buffer) ||
        !ggml_cuda_vmm_buffer_wake_retryable(buffer) ||
        ggml_cuda_vmm_buffer_get_backup_size(buffer) != size) {
        return fail("prepare/commit sleep transition failed");
    }

    if (!ggml_cuda_vmm_buffer_rollback_sleep(buffer) ||
        ggml_cuda_vmm_buffer_is_sleeping(buffer) ||
        ggml_cuda_vmm_buffer_wake_retryable(buffer)) {
        return fail("rollback after committed sleep failed");
    }

    if (!ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
        !ggml_cuda_vmm_buffer_commit_sleep(buffer) ||
        !ggml_cuda_vmm_buffer_wake(buffer) ||
        ggml_cuda_vmm_buffer_is_sleeping(buffer) ||
        ggml_cuda_vmm_buffer_get_backup_size(buffer) != 0) {
        return fail("wake transition failed");
    }

    if (!ggml_cuda_vmm_buffer_destroy(buffer)) {
        std::fprintf(stderr, "FAIL: VMM buffer destruction failed\n");
        return 1;
    }

    std::fprintf(stderr, "PASS: CUDA VMM prepare/commit/rollback/wake/destroy\n");
    return 0;
}
