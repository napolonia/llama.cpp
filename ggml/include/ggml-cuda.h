#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type_vmm(int device);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_is_cuda(ggml_backend_buffer_t buffer);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_is_vmm(ggml_backend_buffer_t buffer);
GGML_BACKEND_API int ggml_backend_cuda_buffer_vmm_get_physical_device(ggml_backend_buffer_t buffer);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_vmm_is_sleeping(ggml_backend_buffer_t buffer);
GGML_BACKEND_API size_t ggml_backend_cuda_buffer_vmm_get_mapped_size(ggml_backend_buffer_t buffer);
GGML_BACKEND_API size_t ggml_backend_cuda_buffer_vmm_get_backup_size(ggml_backend_buffer_t buffer);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_vmm_can_backup(
        size_t required_backup_bytes,
        size_t retained_host_model_bytes);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_vmm_can_allocate_host(
        size_t required_bytes,
        size_t reclaimable_bytes,
        size_t retained_host_model_bytes);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_vmm_can_restore(
        int physical_device,
        size_t restore_bytes,
        size_t total_model_bytes,
        size_t additional_context_compute_bytes);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_vmm_prepare_sleep(ggml_backend_buffer_t buffer);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_vmm_commit_sleep(ggml_backend_buffer_t buffer);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_vmm_rollback_sleep(ggml_backend_buffer_t buffer);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_vmm_wake(ggml_backend_buffer_t buffer);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_vmm_wake_retryable(ggml_backend_buffer_t buffer);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
