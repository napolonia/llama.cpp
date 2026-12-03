#include "common.cuh"
#include "ggml-cuda-vmm.cuh"

#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <limits>
#include <new>
#include <mutex>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

struct ggml_cuda_vmm_buffer {
    int physical_device = -1;
    size_t logical_size = 0;
    size_t mapped_size = 0;

    void * backup = nullptr;

    bool mapped = false;
    bool sleeping = false;
    bool prepared = false;
    bool failed = false;
    bool orphaned = false;
    ggml_cuda_vmm_buffer * orphan_next = nullptr;

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    CUdeviceptr address = 0;
    CUmemGenericAllocationHandle handle = {};
    bool handle_valid = false;
#endif
};

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)


#if defined(GGML_CUDA_VMM_TESTING)
#include <atomic>

static std::atomic<std::uint32_t> ggml_cuda_vmm_test_failure_mask{0};

static bool ggml_cuda_vmm_test_should_fail(enum ggml_cuda_vmm_test_operation operation) {
    const std::uint32_t bit = 1u << static_cast<unsigned int>(operation);
    return (ggml_cuda_vmm_test_failure_mask.fetch_and(~bit, std::memory_order_relaxed) & bit) != 0;
}

void ggml_cuda_vmm_test_fail_next(enum ggml_cuda_vmm_test_operation operation) {
    const std::uint32_t bit = 1u << static_cast<unsigned int>(operation);
    ggml_cuda_vmm_test_failure_mask.fetch_or(bit, std::memory_order_relaxed);
}

void ggml_cuda_vmm_test_reset() {
    ggml_cuda_vmm_test_failure_mask.store(0, std::memory_order_relaxed);
}

static void * ggml_cuda_vmm_allocate_backup(size_t size) {
    if (ggml_cuda_vmm_test_should_fail(GGML_CUDA_VMM_TEST_HOST_ALLOC)) {
        return nullptr;
    }
    return std::malloc(size);
}

#define GGML_CUDA_VMM_TEST_CALL(operation, failure, call) \
    (ggml_cuda_vmm_test_should_fail(operation) ? failure : (call))
#define cuInit(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_INIT, CUDA_ERROR_UNKNOWN, ::cuInit(__VA_ARGS__))
#define cuDeviceGet(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_DEVICE_GET, CUDA_ERROR_UNKNOWN, ::cuDeviceGet(__VA_ARGS__))
#define cuDeviceGetAttribute(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_DEVICE_GET_ATTRIBUTE, CUDA_ERROR_UNKNOWN, ::cuDeviceGetAttribute(__VA_ARGS__))
#define cuMemGetAllocationGranularity(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_MEM_GET_ALLOCATION_GRANULARITY, CUDA_ERROR_UNKNOWN, ::cuMemGetAllocationGranularity(__VA_ARGS__))
#define cuMemAddressReserve(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_MEM_ADDRESS_RESERVE, CUDA_ERROR_UNKNOWN, ::cuMemAddressReserve(__VA_ARGS__))
#define cuMemCreate(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_MEM_CREATE, CUDA_ERROR_UNKNOWN, ::cuMemCreate(__VA_ARGS__))
#define cuMemMap(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_MEM_MAP, CUDA_ERROR_UNKNOWN, ::cuMemMap(__VA_ARGS__))
#define cuMemSetAccess(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_MEM_SET_ACCESS, CUDA_ERROR_UNKNOWN, ::cuMemSetAccess(__VA_ARGS__))
#define cuMemUnmap(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_MEM_UNMAP, CUDA_ERROR_UNKNOWN, ::cuMemUnmap(__VA_ARGS__))
#define cuMemRelease(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_MEM_RELEASE, CUDA_ERROR_UNKNOWN, ::cuMemRelease(__VA_ARGS__))
#define cuMemAddressFree(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_MEM_ADDRESS_FREE, CUDA_ERROR_UNKNOWN, ::cuMemAddressFree(__VA_ARGS__))
#define cuDevicePrimaryCtxRetain(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_DEVICE_PRIMARY_CTX_RETAIN, CUDA_ERROR_UNKNOWN, ::cuDevicePrimaryCtxRetain(__VA_ARGS__))
// CUDA headers expose these legacy names as object-like aliases to the _v2
// symbols. Undefine the aliases before installing test wrappers, and call
// the versioned declarations explicitly to avoid recursive macro expansion.
#undef cuCtxPushCurrent
#define cuCtxPushCurrent(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_CTX_PUSH_CURRENT, CUDA_ERROR_UNKNOWN, ::cuCtxPushCurrent_v2(__VA_ARGS__))
#undef cuCtxPopCurrent
#define cuCtxPopCurrent(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_CTX_POP_CURRENT, CUDA_ERROR_UNKNOWN, ::cuCtxPopCurrent_v2(__VA_ARGS__))
#undef cuDevicePrimaryCtxRelease
#define cuDevicePrimaryCtxRelease(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CU_DEVICE_PRIMARY_CTX_RELEASE, CUDA_ERROR_UNKNOWN, ::cuDevicePrimaryCtxRelease_v2(__VA_ARGS__))



#define cudaSetDevice(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CUDA_SET_DEVICE, cudaErrorUnknown, ::cudaSetDevice(__VA_ARGS__))
#define cudaDeviceSynchronize(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CUDA_DEVICE_SYNCHRONIZE, cudaErrorUnknown, ::cudaDeviceSynchronize(__VA_ARGS__))
#define cudaMemcpy(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CUDA_MEMCPY, cudaErrorUnknown, ::cudaMemcpy(__VA_ARGS__))
#define cudaMemGetInfo(...) GGML_CUDA_VMM_TEST_CALL(GGML_CUDA_VMM_TEST_CUDA_MEM_GET_INFO, cudaErrorUnknown, ::cudaMemGetInfo(__VA_ARGS__))
#else
static void * ggml_cuda_vmm_allocate_backup(size_t size) {
    return std::malloc(size);
}
#endif

static std::mutex ggml_cuda_vmm_orphan_mutex;
static ggml_cuda_vmm_buffer * ggml_cuda_vmm_orphan_head = nullptr;

static bool ggml_cuda_vmm_buffer_destroy_impl(ggml_cuda_vmm_buffer * buffer);
static bool ggml_cuda_vmm_retry_orphaned_buffers();

static void ggml_cuda_vmm_remove_orphan_locked(ggml_cuda_vmm_buffer * buffer) {
    ggml_cuda_vmm_buffer ** current = &ggml_cuda_vmm_orphan_head;
    while (*current != nullptr) {
        if (*current == buffer) {
            *current = buffer->orphan_next;
            buffer->orphan_next = nullptr;
            buffer->orphaned = false;
            return;
        }
        current = &(*current)->orphan_next;
    }
}

static void ggml_cuda_vmm_add_orphan_locked(ggml_cuda_vmm_buffer * buffer) {
    if (!buffer->orphaned) {
        buffer->orphan_next = ggml_cuda_vmm_orphan_head;
        ggml_cuda_vmm_orphan_head = buffer;
        buffer->orphaned = true;
    }
}

static bool ggml_cuda_vmm_retry_orphaned_buffers() {
    std::lock_guard<std::mutex> lock(ggml_cuda_vmm_orphan_mutex);
    bool success = true;
    ggml_cuda_vmm_buffer ** current = &ggml_cuda_vmm_orphan_head;

    while (*current != nullptr) {
        ggml_cuda_vmm_buffer * buffer = *current;
        ggml_cuda_vmm_buffer * next = buffer->orphan_next;

        if (ggml_cuda_vmm_buffer_destroy_impl(buffer)) {
            *current = next;
        } else {
            success = false;
            current = &buffer->orphan_next;
        }
    }

    return success;
}

static bool ggml_cuda_vmm_get_available_host_memory(size_t * available_bytes) {
    if (!available_bytes) {
        return false;
    }

#if defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    if (!meminfo) {
        return false;
    }

    std::string key;
    std::string unit;
    std::uint64_t available_kb = 0;
    bool found = false;

    while (meminfo >> key >> available_kb >> unit) {
        if (key == "MemAvailable:") {
            found = unit == "kB";
            break;
        }
    }

    if (!found || available_kb > std::numeric_limits<size_t>::max() / 1024) {
        return false;
    }

    *available_bytes = static_cast<size_t>(available_kb) * 1024;
    return true;
#elif defined(_WIN32)
    MEMORYSTATUSEX memory_status = {};
    memory_status.dwLength = sizeof(memory_status);
    if (!GlobalMemoryStatusEx(&memory_status)
            || memory_status.ullAvailPhys > std::numeric_limits<size_t>::max()) {
        return false;
    }

    *available_bytes = static_cast<size_t>(memory_status.ullAvailPhys);
    return true;
#else
    // Fail closed on platforms without an implemented host-memory query.
    return false;
#endif
}

bool ggml_cuda_vmm_can_backup(
        size_t required_backup_bytes,
        size_t retained_host_model_bytes,
        size_t max_ram_bytes,
        size_t reserve_bytes) {
    if (required_backup_bytes == 0 ||
        retained_host_model_bytes > max_ram_bytes ||
        required_backup_bytes > max_ram_bytes - retained_host_model_bytes) {
        return false;
    }

    size_t available_bytes = 0;
    if (!ggml_cuda_vmm_get_available_host_memory(&available_bytes)) {
        return false;
    }

    return required_backup_bytes <= available_bytes
        && reserve_bytes <= available_bytes - required_backup_bytes;
}

bool ggml_cuda_vmm_can_allocate_host(
        size_t required_bytes,
        size_t reclaimable_bytes,
        size_t retained_host_model_bytes,
        size_t max_ram_bytes,
        size_t reserve_bytes) {
    if (retained_host_model_bytes > max_ram_bytes ||
        required_bytes > max_ram_bytes - retained_host_model_bytes) {
        return false;
    }

    size_t available_bytes = 0;
    if (required_bytes == 0) {
        return true;
    }

    if (!ggml_cuda_vmm_get_available_host_memory(&available_bytes)) {
        return false;
    }

    // Sleeping VMM backups are pageable allocations that successful restore
    // releases. Count only their exact logical allocation size as reclaimable.
    if (reclaimable_bytes > std::numeric_limits<size_t>::max() - available_bytes) {
        available_bytes = std::numeric_limits<size_t>::max();
    } else {
        available_bytes += reclaimable_bytes;
    }

    return required_bytes <= available_bytes
        && reserve_bytes <= available_bytes - required_bytes;
}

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
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            device) != CUDA_SUCCESS) {
        return false;
    }

    return supported != 0;
}

static bool ggml_cuda_vmm_set_device(int physical_device) {
    return cudaSetDevice(physical_device) == cudaSuccess;
}

bool ggml_cuda_vmm_can_restore(
        int physical_device,
        size_t restore_bytes,
        size_t total_model_bytes,
        size_t additional_context_compute_bytes,
        size_t max_vram_bytes,
        size_t reserve_bytes) {
    if (total_model_bytes == 0 || total_model_bytes > max_vram_bytes) {
        return false;
    }

    // The configured VRAM budget covers both retained model weights and
    // the GPU context/compute allocations that must be recreated.
    if (additional_context_compute_bytes >
        std::numeric_limits<size_t>::max() - total_model_bytes) {
        return false;
    }
    if (total_model_bytes + additional_context_compute_bytes > max_vram_bytes) {
        return false;
    }

    if (restore_bytes > std::numeric_limits<size_t>::max() - additional_context_compute_bytes) {
        return false;
    }

    const size_t required_bytes = restore_bytes + additional_context_compute_bytes;
    if (required_bytes == 0) {
        return true;
    }

    if (!ggml_cuda_vmm_set_device(physical_device)) {
        return false;
    }

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    const cudaError_t status = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (status != cudaSuccess || total_bytes == 0) {
        GGML_LOG_WARN(
            "%s: cudaMemGetInfo failed during VMM wake preflight (error %d)\n",
            __func__,
            (int) status);
        return false;
    }

    return total_model_bytes <= total_bytes
        && required_bytes <= free_bytes
        && reserve_bytes <= free_bytes - required_bytes;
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
    const CUresult device_result = cuDeviceGet(&device, buffer->physical_device);
    if (device_result != CUDA_SUCCESS) {
        GGML_LOG_ERROR("%s: cuDeviceGet failed during VMM map (error %d)\n", __func__, (int) device_result);
        return false;
    }

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;

    const CUresult create_result = cuMemCreate(&buffer->handle, buffer->mapped_size, &prop, 0);
    if (create_result != CUDA_SUCCESS) {
        GGML_LOG_ERROR("%s: cuMemCreate failed during VMM map (bytes=%zu, error %d)\n", __func__, buffer->mapped_size, (int) create_result);
        return false;
    }
    buffer->handle_valid = true;

    const CUresult map_result = cuMemMap(buffer->address, buffer->mapped_size, 0, buffer->handle, 0);
    if (map_result != CUDA_SUCCESS) {
        GGML_LOG_ERROR("%s: cuMemMap failed during VMM map (bytes=%zu, error %d)\n", __func__, buffer->mapped_size, (int) map_result);
        if (!ggml_cuda_vmm_release_handle(buffer)) {
            buffer->failed = true;
        }
        return false;
    }
    buffer->mapped = true;

    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    const CUresult access_result = cuMemSetAccess(buffer->address, buffer->mapped_size, &access, 1);
    if (access_result != CUDA_SUCCESS) {
        GGML_LOG_ERROR("%s: cuMemSetAccess failed during VMM map (error %d)\n", __func__, (int) access_result);
        if (cuMemUnmap(buffer->address, buffer->mapped_size) == CUDA_SUCCESS) {
            buffer->mapped = false;
            if (!ggml_cuda_vmm_release_handle(buffer)) {
                buffer->failed = true;
            }
        } else {
            // Keep the handle and VA bookkeeping intact so destruction can retry the unmap.
            buffer->failed = true;
        }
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
        GGML_LOG_ERROR("%s: CUDA restore copy/synchronization failed (copy=%d, sync=%d: %s)\n", __func__, (int) copy_result, (int) sync_result, cudaGetErrorString(sync_result));
        if (cuMemUnmap(buffer->address, buffer->mapped_size) == CUDA_SUCCESS) {
            buffer->mapped = false;
            if (!ggml_cuda_vmm_release_handle(buffer)) {
                buffer->failed = true;
            }
        } else {
            // Retain the handle while the mapping is still present.
            buffer->failed = true;
        }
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
    if (!ggml_cuda_vmm_retry_orphaned_buffers()) {
        GGML_LOG_ERROR(
            "%s: refusing new VMM allocation while previous resource cleanup is incomplete\n",
            __func__);
        return nullptr;
    }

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
        ggml_cuda_vmm_buffer_destroy(buffer);
        return nullptr;
    }

    return buffer;
}

// Phase 1: copy the contents to pageable host RAM without changing the mapping.
bool ggml_cuda_vmm_buffer_prepare_sleep(ggml_cuda_vmm_buffer * buffer) {
    if (!buffer || buffer->failed || buffer->sleeping || buffer->prepared || !buffer->mapped) {
        return false;
    }

    if (!ggml_cuda_vmm_set_device(buffer->physical_device)) {
        GGML_LOG_ERROR("%s: failed to select CUDA device %d before VMM sleep backup\n", __func__, buffer->physical_device);
        return false;
    }
    const cudaError_t initial_sync = cudaDeviceSynchronize();
    if (initial_sync != cudaSuccess) {
        GGML_LOG_ERROR("%s: CUDA synchronization failed before VMM sleep backup (error %d: %s)\n", __func__, (int) initial_sync, cudaGetErrorString(initial_sync));
        return false;
    }

    void * backup = ggml_cuda_vmm_allocate_backup(buffer->logical_size);
    if (!backup) {
        GGML_LOG_ERROR("%s: failed to allocate pageable VMM sleep backup (bytes=%zu)\n", __func__, buffer->logical_size);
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
        GGML_LOG_ERROR("%s: CUDA device-to-host VMM sleep backup failed (copy=%d, sync=%d: %s)\n", __func__, (int) copy_result, (int) sync_result, cudaGetErrorString(sync_result));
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

    if (!ggml_cuda_vmm_set_device(buffer->physical_device)) {
        GGML_LOG_ERROR("%s: failed to select CUDA device %d before VMM sleep unmap\n", __func__, buffer->physical_device);
        return false;
    }
    const CUresult unmap_result = cuMemUnmap(buffer->address, buffer->mapped_size);
    if (unmap_result != CUDA_SUCCESS) {
        GGML_LOG_ERROR("%s: cuMemUnmap failed while committing VMM sleep (bytes=%zu, error %d)\n", __func__, buffer->mapped_size, (int) unmap_result);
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
        return buffer->mapped && !buffer->prepared;
    }

    if (!buffer->backup || buffer->mapped ||
        !ggml_cuda_vmm_set_device(buffer->physical_device)) {
        return false;
    }

    return ggml_cuda_vmm_restore(buffer);
}

bool ggml_cuda_vmm_buffer_wake_retryable(const ggml_cuda_vmm_buffer * buffer) {
    return buffer && !buffer->failed && buffer->sleeping &&
        !buffer->mapped && !buffer->prepared && !buffer->handle_valid &&
        buffer->backup != nullptr;
}

static bool ggml_cuda_vmm_push_cleanup_context(int physical_device, CUdevice * device, bool * pushed) {
    *pushed = false;

    if (ggml_cuda_vmm_set_device(physical_device)) {
        return cuDeviceGet(device, physical_device) == CUDA_SUCCESS;
    }

    // Runtime device selection can fail during teardown. Try to activate the
    // device's primary context directly so Driver API resources can still be released.
    if (cuInit(0) != CUDA_SUCCESS ||
        cuDeviceGet(device, physical_device) != CUDA_SUCCESS) {
        return false;
    }

    CUcontext context;
    if (cuDevicePrimaryCtxRetain(&context, *device) != CUDA_SUCCESS) {
        return false;
    }

    if (cuCtxPushCurrent(context) != CUDA_SUCCESS) {
        cuDevicePrimaryCtxRelease(*device);
        return false;
    }

    *pushed = true;
    return true;
}

static void ggml_cuda_vmm_pop_cleanup_context(CUdevice device, bool pushed) {
    if (!pushed) {
        return;
    }

    CUcontext context;
    if (cuCtxPopCurrent(&context) != CUDA_SUCCESS) {
        // Do not release a primary context that may still be current.
        GGML_LOG_ERROR("%s: failed to pop CUDA cleanup context; retaining primary-context reference\n", __func__);
        return;
    }

    if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) {
        GGML_LOG_ERROR("%s: failed to release CUDA primary context\n", __func__);
    }
}

static bool ggml_cuda_vmm_buffer_destroy_impl(ggml_cuda_vmm_buffer * buffer) {
    if (!buffer) {
        return true;
    }

    CUdevice device = {};
    bool pushed = false;
    bool success = ggml_cuda_vmm_push_cleanup_context(buffer->physical_device, &device, &pushed);
    if (!success) {
        GGML_LOG_ERROR("%s: unable to activate CUDA device %d for VMM resource cleanup\n",
                __func__, buffer->physical_device);
    }

    if (success && buffer->mapped) {
        const CUresult result = cuMemUnmap(buffer->address, buffer->mapped_size);
        if (result == CUDA_SUCCESS) {
            buffer->mapped = false;
        } else {
            GGML_LOG_ERROR("%s: cuMemUnmap failed during VMM buffer destruction (error %d)\n",
                    __func__, (int) result);
            success = false;
        }
    }

    // Do not release a handle or free its VA while a mapping may still exist.
    if (success && !buffer->mapped && buffer->handle_valid) {
        if (!ggml_cuda_vmm_release_handle(buffer)) {
            GGML_LOG_ERROR("%s: cuMemRelease failed during VMM buffer destruction\n", __func__);
            success = false;
        }
    }

    if (success && !buffer->mapped && !buffer->handle_valid && buffer->address != 0) {
        const CUresult result = cuMemAddressFree(buffer->address, buffer->mapped_size);
        if (result == CUDA_SUCCESS) {
            buffer->address = 0;
        } else {
            GGML_LOG_ERROR("%s: cuMemAddressFree failed during VMM buffer destruction (error %d)\n",
                    __func__, (int) result);
            success = false;
        }
    }

    ggml_cuda_vmm_pop_cleanup_context(device, pushed);
    std::free(buffer->backup);
    buffer->backup = nullptr;

    if (!success || buffer->mapped || buffer->handle_valid || buffer->address != 0) {
        // Keep the bookkeeping object alive rather than discard the only record
        // of a CUDA resource that could not be released safely.
        return false;
    }

    delete buffer;
    return true;
}

bool ggml_cuda_vmm_buffer_destroy(ggml_cuda_vmm_buffer * buffer) {
    if (!buffer) {
        return true;
    }

    std::lock_guard<std::mutex> lock(ggml_cuda_vmm_orphan_mutex);
    ggml_cuda_vmm_remove_orphan_locked(buffer);

    if (ggml_cuda_vmm_buffer_destroy_impl(buffer)) {
        return true;
    }

    // Keep the CUDA resource record reachable for a later cleanup retry.
    ggml_cuda_vmm_add_orphan_locked(buffer);
    return false;
}

void * ggml_cuda_vmm_buffer_get_ptr(ggml_cuda_vmm_buffer * buffer) {
    return buffer ? reinterpret_cast<void *>(buffer->address) : nullptr;
}

bool ggml_cuda_vmm_buffer_is_sleeping(const ggml_cuda_vmm_buffer * buffer) {
    return buffer && buffer->sleeping;
}

size_t ggml_cuda_vmm_buffer_get_mapped_size(const ggml_cuda_vmm_buffer * buffer) {
    return buffer ? buffer->mapped_size : 0;
}

size_t ggml_cuda_vmm_buffer_get_backup_size(const ggml_cuda_vmm_buffer * buffer) {
    return buffer && buffer->sleeping && buffer->backup ? buffer->logical_size : 0;
}

#if defined(GGML_CUDA_VMM_TESTING)
bool ggml_cuda_vmm_test_get_state(
        const ggml_cuda_vmm_buffer * buffer,
        struct ggml_cuda_vmm_test_state * state) {
    if (!buffer || !state) {
        return false;
    }

    state->mapped = buffer->mapped;
    state->sleeping = buffer->sleeping;
    state->prepared = buffer->prepared;
    state->failed = buffer->failed;
    state->orphaned = buffer->orphaned;
    state->handle_valid = buffer->handle_valid;
    state->has_backup = buffer->backup != nullptr;
    state->backup_size = buffer->backup ? buffer->logical_size : 0;
    return true;
}
#endif

#else

bool ggml_cuda_vmm_can_backup(size_t, size_t, size_t, size_t) {
    return false;
}

bool ggml_cuda_vmm_can_allocate_host(size_t, size_t, size_t, size_t, size_t) {
    return false;
}

bool ggml_cuda_vmm_can_restore(int, size_t, size_t, size_t, size_t, size_t) {
    return false;
}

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

bool ggml_cuda_vmm_buffer_wake_retryable(const ggml_cuda_vmm_buffer *) {
    return false;
}

bool ggml_cuda_vmm_buffer_destroy(ggml_cuda_vmm_buffer * buffer) {
    delete buffer;
    return true;
}

void * ggml_cuda_vmm_buffer_get_ptr(ggml_cuda_vmm_buffer *) {
    return nullptr;
}

bool ggml_cuda_vmm_buffer_is_sleeping(const ggml_cuda_vmm_buffer *) {
    return false;
}

size_t ggml_cuda_vmm_buffer_get_mapped_size(const ggml_cuda_vmm_buffer *) {
    return 0;
}

size_t ggml_cuda_vmm_buffer_get_backup_size(const ggml_cuda_vmm_buffer *) {
    return 0;
}

#endif
