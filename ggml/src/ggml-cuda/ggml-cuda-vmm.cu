#include "common.cuh"
#include "ggml-cuda-vmm.cuh"

#include <cstdlib>
#include <limits>
#include <new>

struct ggml_cuda_vmm_buffer {
    int physical_device = -1;
    size_t logical_size = 0;
    size_t mapped_size = 0;

    void * backup = nullptr;

    bool mapped = false;
    bool sleeping = false;
    bool prepared = false;
    bool failed = false;

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    CUdeviceptr address = 0;
    CUmemGenericAllocationHandle handle = {};
    bool handle_valid = false;
#endif
};

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_vmm_is_supported(int physical_device) {
    if (cuInit(0) != CUDA_SUCCESS) {
        return false;
    }

    CUdevice device;
    if (cuDeviceGet(&device, physical_device) != CUDA_SUCCESS) {
        return false;
    }

    int supported = 0;
    if (cuDeviceGetAttribute(
            &supported,
            CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
            device) != CUDA_SUCCESS) {
        return false;
    }

    return supported != 0;
}

static bool ggml_cuda_vmm_set_device(int physical_device) {
    return cudaSetDevice(physical_device) == cudaSuccess;
}

static bool ggml_cuda_vmm_release_handle(ggml_cuda_vmm_buffer * buffer) {
    if (!buffer->handle_valid) {
        return true;
    }

    if (cuMemRelease(buffer->handle) != CUDA_SUCCESS) {
        return false;
    }

    buffer->handle_valid = false;
    buffer->handle = {};
    return true;
}

// Creates a new physical allocation and maps it at the buffer's existing VA.
static bool ggml_cuda_vmm_map(ggml_cuda_vmm_buffer * buffer) {
    CUdevice device;
    if (cuDeviceGet(&device, buffer->physical_device) != CUDA_SUCCESS) {
        return false;
    }

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;

    if (cuMemCreate(&buffer->handle, buffer->mapped_size, &prop, 0) != CUDA_SUCCESS) {
        return false;
    }
    buffer->handle_valid = true;

    if (cuMemMap(buffer->address, buffer->mapped_size, 0, buffer->handle, 0) != CUDA_SUCCESS) {
        ggml_cuda_vmm_release_handle(buffer);
        return false;
    }
    buffer->mapped = true;

    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    if (cuMemSetAccess(buffer->address, buffer->mapped_size, &access, 1) != CUDA_SUCCESS) {
        if (cuMemUnmap(buffer->address, buffer->mapped_size) == CUDA_SUCCESS) {
            buffer->mapped = false;
        } else {
            buffer->failed = true;
        }

        ggml_cuda_vmm_release_handle(buffer);
        return false;
    }

    return true;
}

// Restore the backup at the original VA. On success, the backup is released.
static bool ggml_cuda_vmm_restore(ggml_cuda_vmm_buffer * buffer) {
    if (!ggml_cuda_vmm_map(buffer)) {
        return false;
    }

    const cudaError_t copy_result = cudaMemcpy(
        reinterpret_cast<void *>(buffer->address),
        buffer->backup,
        buffer->logical_size,
        cudaMemcpyHostToDevice);

    const cudaError_t sync_result = copy_result == cudaSuccess
        ? cudaDeviceSynchronize()
        : copy_result;

    if (sync_result != cudaSuccess) {
        if (cuMemUnmap(buffer->address, buffer->mapped_size) == CUDA_SUCCESS) {
            buffer->mapped = false;
        } else {
            buffer->failed = true;
        }

        ggml_cuda_vmm_release_handle(buffer);
        return false;
    }

    if (!ggml_cuda_vmm_release_handle(buffer)) {
        buffer->failed = true;
        return false;
    }

    std::free(buffer->backup);
    buffer->backup = nullptr;
    buffer->sleeping = false;
    buffer->prepared = false;
    return true;
}

ggml_cuda_vmm_buffer * ggml_cuda_vmm_buffer_create(int physical_device, size_t size) {
    if (size == 0 || !ggml_cuda_vmm_set_device(physical_device) || cuInit(0) != CUDA_SUCCESS) {
        return nullptr;
    }

    CUdevice device;
    if (cuDeviceGet(&device, physical_device) != CUDA_SUCCESS) {
        return nullptr;
    }

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;

    size_t granularity = 0;
    if (cuMemGetAllocationGranularity(
            &granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        granularity == 0 ||
        size > std::numeric_limits<size_t>::max() - (granularity - 1)) {
        return nullptr;
    }

    const size_t mapped_size = ((size + granularity - 1) / granularity) * granularity;

    auto * buffer = new (std::nothrow) ggml_cuda_vmm_buffer;
    if (!buffer) {
        return nullptr;
    }

    buffer->physical_device = physical_device;
    buffer->logical_size = size;
    buffer->mapped_size = mapped_size;

    if (cuMemAddressReserve(
            &buffer->address, mapped_size, granularity, 0, 0) != CUDA_SUCCESS) {
        delete buffer;
        return nullptr;
    }

    if (!ggml_cuda_vmm_map(buffer) || !ggml_cuda_vmm_release_handle(buffer)) {
        if (buffer->mapped && cuMemUnmap(buffer->address, mapped_size) == CUDA_SUCCESS) {
            buffer->mapped = false;
        }

        if (!buffer->mapped) {
            cuMemAddressFree(buffer->address, mapped_size);
        }

        delete buffer;
        return nullptr;
    }

    return buffer;
}

// Phase 1: copy the contents to pageable host RAM without changing the mapping.
bool ggml_cuda_vmm_buffer_prepare_sleep(ggml_cuda_vmm_buffer * buffer) {
    if (!buffer || buffer->failed || buffer->sleeping || buffer->prepared || !buffer->mapped) {
        return false;
    }

    if (!ggml_cuda_vmm_set_device(buffer->physical_device) ||
        cudaDeviceSynchronize() != cudaSuccess) {
        return false;
    }

    void * backup = std::malloc(buffer->logical_size);
    if (!backup) {
        return false;
    }

    const cudaError_t copy_result = cudaMemcpy(
        backup,
        reinterpret_cast<void *>(buffer->address),
        buffer->logical_size,
        cudaMemcpyDeviceToHost);

    const cudaError_t sync_result = copy_result == cudaSuccess
        ? cudaDeviceSynchronize()
        : copy_result;

    if (sync_result != cudaSuccess) {
        std::free(backup);
        return false;
    }

    buffer->backup = backup;
    buffer->prepared = true;
    return true;
}

// Phase 2: release the VRAM mapping after every buffer has been prepared.
bool ggml_cuda_vmm_buffer_commit_sleep(ggml_cuda_vmm_buffer * buffer) {
    if (!buffer || buffer->failed || !buffer->prepared || !buffer->mapped) {
        return false;
    }

    if (!ggml_cuda_vmm_set_device(buffer->physical_device) ||
        cuMemUnmap(buffer->address, buffer->mapped_size) != CUDA_SUCCESS) {
        return false;
    }

    buffer->mapped = false;
    buffer->sleeping = true;
    buffer->prepared = false;
    return true;
}

// Discard an uncommitted backup, or restore a buffer whose unmap was committed.
bool ggml_cuda_vmm_buffer_rollback_sleep(ggml_cuda_vmm_buffer * buffer) {
    if (!buffer || buffer->failed) {
        return false;
    }

    if (buffer->mapped && buffer->prepared) {
        std::free(buffer->backup);
        buffer->backup = nullptr;
        buffer->prepared = false;
        return true;
    }

    if (buffer->sleeping && !buffer->mapped && buffer->backup) {
        if (!ggml_cuda_vmm_set_device(buffer->physical_device)) {
            return false;
        }
        return ggml_cuda_vmm_restore(buffer);
    }

    return buffer->mapped && !buffer->prepared && !buffer->sleeping;
}

bool ggml_cuda_vmm_buffer_wake(ggml_cuda_vmm_buffer * buffer) {
    if (!buffer || buffer->failed) {
        return false;
    }

    if (!buffer->sleeping) {
        return buffer->mapped;
    }

    if (!buffer->backup || buffer->mapped ||
        !ggml_cuda_vmm_set_device(buffer->physical_device)) {
        return false;
    }

    return ggml_cuda_vmm_restore(buffer);
}

void ggml_cuda_vmm_buffer_destroy(ggml_cuda_vmm_buffer * buffer) {
    if (!buffer) {
        return;
    }

    if (ggml_cuda_vmm_set_device(buffer->physical_device)) {
        if (buffer->mapped &&
            cuMemUnmap(buffer->address, buffer->mapped_size) == CUDA_SUCCESS) {
            buffer->mapped = false;
        }

        ggml_cuda_vmm_release_handle(buffer);

        // Do not free the VA if it is still mapped; leaking it is safer than
        // freeing an address range that still has a physical allocation attached.
        if (!buffer->mapped && buffer->address != 0) {
            cuMemAddressFree(buffer->address, buffer->mapped_size);
            buffer->address = 0;
        }
    }

    std::free(buffer->backup);
    delete buffer;
}

void * ggml_cuda_vmm_buffer_get_ptr(ggml_cuda_vmm_buffer * buffer) {
    return buffer ? reinterpret_cast<void *>(buffer->address) : nullptr;
}

bool ggml_cuda_vmm_buffer_is_sleeping(const ggml_cuda_vmm_buffer * buffer) {
    return buffer && buffer->sleeping;
}

#else

bool ggml_cuda_vmm_is_supported(int) {
    return false;
}

ggml_cuda_vmm_buffer * ggml_cuda_vmm_buffer_create(int, size_t) {
    return nullptr;
}

bool ggml_cuda_vmm_buffer_prepare_sleep(ggml_cuda_vmm_buffer *) {
    return false;
}

bool ggml_cuda_vmm_buffer_commit_sleep(ggml_cuda_vmm_buffer *) {
    return false;
}

bool ggml_cuda_vmm_buffer_rollback_sleep(ggml_cuda_vmm_buffer *) {
    return false;
}

bool ggml_cuda_vmm_buffer_wake(ggml_cuda_vmm_buffer *) {
    return false;
}

void ggml_cuda_vmm_buffer_destroy(ggml_cuda_vmm_buffer * buffer) {
    delete buffer;
}

void * ggml_cuda_vmm_buffer_get_ptr(ggml_cuda_vmm_buffer *) {
    return nullptr;
}

bool ggml_cuda_vmm_buffer_is_sleeping(const ggml_cuda_vmm_buffer *) {
    return false;
}

#endif
