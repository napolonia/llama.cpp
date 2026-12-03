#pragma once

#include <cstddef>

struct ggml_cuda_vmm_buffer;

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
