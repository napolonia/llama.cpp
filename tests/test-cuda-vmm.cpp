#include "ggml-cuda-vmm.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>
#include <vector>

static bool check_contents(void * device_ptr, const std::vector<uint8_t> & expected) {
    std::vector<uint8_t> actual(expected.size());

    if (cudaMemcpy(actual.data(), device_ptr, actual.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: unable to read VMM buffer contents\n");
        return false;
    }

    if (actual != expected) {
        std::fprintf(stderr, "FAIL: VMM buffer contents changed across sleep/wake\n");
        return false;
    }

    return true;
}

int main() {
    // This test needs a CUDA device with VMM support, but never loads a model.
    if (!ggml_cuda_vmm_is_supported(0)) {
        std::fprintf(stderr, "SKIP: CUDA device 0 does not support VMM\n");
        return 77;
    }

    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: unable to select CUDA device 0\n");
        return 1;
    }

    if (ggml_cuda_vmm_buffer_create(0, 0) != nullptr) {
        std::fprintf(stderr, "FAIL: zero-sized VMM allocation unexpectedly succeeded\n");
        return 1;
    }

    if (ggml_cuda_vmm_buffer_prepare_sleep(nullptr) ||
        ggml_cuda_vmm_buffer_commit_sleep(nullptr) ||
        ggml_cuda_vmm_buffer_rollback_sleep(nullptr) ||
        ggml_cuda_vmm_buffer_wake(nullptr) ||
        ggml_cuda_vmm_buffer_wake_retryable(nullptr) ||
        !ggml_cuda_vmm_buffer_destroy(nullptr)) {
        std::fprintf(stderr, "FAIL: null-buffer API contract failed\n");
        return 1;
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

    void * const original_ptr = ggml_cuda_vmm_buffer_get_ptr(buffer);
    std::vector<uint8_t> expected(size);
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = static_cast<uint8_t>((i * 37 + 11) & 0xff);
    }

    if (!original_ptr ||
        ggml_cuda_vmm_buffer_get_mapped_size(buffer) < size ||
        ggml_cuda_vmm_buffer_is_sleeping(buffer) ||
        !ggml_cuda_vmm_buffer_wake(buffer) ||
        !ggml_cuda_vmm_buffer_rollback_sleep(buffer)) {
        return fail("new buffer has invalid initial state or awake no-op transitions failed");
    }

    if (cudaMemcpy(original_ptr, expected.data(), size, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        return fail("unable to initialize VMM buffer contents");
    }

    if (ggml_cuda_vmm_buffer_commit_sleep(buffer)) {
        return fail("commit unexpectedly succeeded before prepare");
    }

    if (!ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
        ggml_cuda_vmm_buffer_prepare_sleep(buffer)) {
        return fail("prepare transition or duplicate-prepare rejection failed");
    }

    if (!ggml_cuda_vmm_buffer_rollback_sleep(buffer) ||
        ggml_cuda_vmm_buffer_is_sleeping(buffer) ||
        ggml_cuda_vmm_buffer_get_backup_size(buffer) != 0 ||
        !check_contents(original_ptr, expected)) {
        return fail("rollback of prepared buffer did not preserve contents");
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
        ggml_cuda_vmm_buffer_wake_retryable(buffer) ||
        ggml_cuda_vmm_buffer_get_backup_size(buffer) != 0 ||
        ggml_cuda_vmm_buffer_get_ptr(buffer) != original_ptr ||
        !check_contents(original_ptr, expected)) {
        return fail("rollback after committed sleep did not restore original contents and address");
    }

    if (!ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
        !ggml_cuda_vmm_buffer_commit_sleep(buffer) ||
        !ggml_cuda_vmm_buffer_wake(buffer) ||
        ggml_cuda_vmm_buffer_is_sleeping(buffer) ||
        ggml_cuda_vmm_buffer_wake_retryable(buffer) ||
        ggml_cuda_vmm_buffer_get_backup_size(buffer) != 0 ||
        ggml_cuda_vmm_buffer_get_ptr(buffer) != original_ptr ||
        !check_contents(original_ptr, expected)) {
        return fail("wake did not restore original contents and address");
    }

    // Destruction must also clean up a prepared buffer with a host backup.
    if (!ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
        !ggml_cuda_vmm_buffer_destroy(buffer)) {
        std::fprintf(stderr, "FAIL: destruction of prepared VMM buffer failed\n");
        return 1;
    }
    buffer = nullptr;

    // A sleeping buffer has no physical mapping, but still owns its VA
    // reservation and pageable-RAM backup; destruction must release both.
    ggml_cuda_vmm_buffer * sleeping_buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!sleeping_buffer ||
        !ggml_cuda_vmm_buffer_prepare_sleep(sleeping_buffer) ||
        !ggml_cuda_vmm_buffer_commit_sleep(sleeping_buffer) ||
        !ggml_cuda_vmm_buffer_is_sleeping(sleeping_buffer) ||
        ggml_cuda_vmm_buffer_get_backup_size(sleeping_buffer) != size ||
        !ggml_cuda_vmm_buffer_destroy(sleeping_buffer)) {
        std::fprintf(stderr, "FAIL: destruction of sleeping VMM buffer failed\n");
        if (sleeping_buffer) {
            ggml_cuda_vmm_buffer_destroy(sleeping_buffer);
        }
        return 1;
    }

    std::fprintf(stderr, "PASS: CUDA VMM contents, transitions and state-aware destruction\n");
    return 0;
}
