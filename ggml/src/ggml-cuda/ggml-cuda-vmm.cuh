#pragma once

#include <cstddef>

struct ggml_cuda_vmm_buffer;

#if defined(GGML_CUDA_VMM_TESTING)
// Private fault-injection controls. These declarations are absent from production builds.
enum ggml_cuda_vmm_test_operation {
    GGML_CUDA_VMM_TEST_HOST_ALLOC = 0,
    GGML_CUDA_VMM_TEST_CU_INIT,
    GGML_CUDA_VMM_TEST_CU_DEVICE_GET,
    GGML_CUDA_VMM_TEST_CU_DEVICE_GET_ATTRIBUTE,
    GGML_CUDA_VMM_TEST_CU_MEM_GET_ALLOCATION_GRANULARITY,
    GGML_CUDA_VMM_TEST_CU_MEM_ADDRESS_RESERVE,
    GGML_CUDA_VMM_TEST_CU_MEM_CREATE,
    GGML_CUDA_VMM_TEST_CU_MEM_MAP,
    GGML_CUDA_VMM_TEST_CU_MEM_SET_ACCESS,
    GGML_CUDA_VMM_TEST_CU_MEM_UNMAP,
    GGML_CUDA_VMM_TEST_CU_MEM_RELEASE,
    GGML_CUDA_VMM_TEST_CU_MEM_ADDRESS_FREE,
    GGML_CUDA_VMM_TEST_CU_DEVICE_PRIMARY_CTX_RETAIN,
    GGML_CUDA_VMM_TEST_CU_CTX_PUSH_CURRENT,
    GGML_CUDA_VMM_TEST_CU_CTX_POP_CURRENT,
    GGML_CUDA_VMM_TEST_CU_DEVICE_PRIMARY_CTX_RELEASE,
    GGML_CUDA_VMM_TEST_CUDA_SET_DEVICE,
    GGML_CUDA_VMM_TEST_CUDA_DEVICE_SYNCHRONIZE,
    GGML_CUDA_VMM_TEST_CUDA_MEMCPY,
    GGML_CUDA_VMM_TEST_CUDA_MEM_GET_INFO,
};

void ggml_cuda_vmm_test_fail_next(enum ggml_cuda_vmm_test_operation operation);
void ggml_cuda_vmm_test_reset();

struct ggml_cuda_vmm_test_state {
    bool mapped;
    bool sleeping;
    bool prepared;
    bool failed;
    bool orphaned;
    bool handle_valid;
    bool has_backup;
    size_t backup_size;
};

bool ggml_cuda_vmm_test_get_state(
        const ggml_cuda_vmm_buffer * buffer,
        struct ggml_cuda_vmm_test_state * state);
#endif

// physical_device is the physical CUDA ordinal, not llama.cpp's virtual device ID.
bool ggml_cuda_vmm_can_backup(
        size_t required_backup_bytes,
        size_t retained_host_model_bytes,
        size_t max_ram_bytes,
        size_t reserve_bytes);
bool ggml_cuda_vmm_can_allocate_host(
        size_t required_bytes,
        size_t reclaimable_bytes,
        size_t retained_host_model_bytes,
        size_t max_ram_bytes,
        size_t reserve_bytes);
bool ggml_cuda_vmm_can_restore(
        int physical_device,
        size_t restore_bytes,
        size_t total_model_bytes,
        size_t additional_context_compute_bytes,
        size_t max_vram_bytes,
        size_t reserve_bytes);
bool ggml_cuda_vmm_is_supported(int physical_device);
ggml_cuda_vmm_buffer * ggml_cuda_vmm_buffer_create(int physical_device, size_t size);

bool ggml_cuda_vmm_buffer_prepare_sleep(ggml_cuda_vmm_buffer * buffer);
bool ggml_cuda_vmm_buffer_commit_sleep(ggml_cuda_vmm_buffer * buffer);
bool ggml_cuda_vmm_buffer_rollback_sleep(ggml_cuda_vmm_buffer * buffer);

bool ggml_cuda_vmm_buffer_wake(ggml_cuda_vmm_buffer * buffer);
bool ggml_cuda_vmm_buffer_wake_retryable(const ggml_cuda_vmm_buffer * buffer);
bool ggml_cuda_vmm_buffer_destroy(ggml_cuda_vmm_buffer * buffer);

void * ggml_cuda_vmm_buffer_get_ptr(ggml_cuda_vmm_buffer * buffer);
bool ggml_cuda_vmm_buffer_is_sleeping(const ggml_cuda_vmm_buffer * buffer);
size_t ggml_cuda_vmm_buffer_get_mapped_size(const ggml_cuda_vmm_buffer * buffer);
size_t ggml_cuda_vmm_buffer_get_backup_size(const ggml_cuda_vmm_buffer * buffer);
