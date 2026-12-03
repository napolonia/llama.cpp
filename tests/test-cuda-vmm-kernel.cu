#include "ggml-cuda-vmm.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

__global__ static void vmm_transform(uint32_t * values, size_t count) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        values[index] = values[index] * 3u + 7u;
    }
}

static bool run_kernel(void * device_ptr, size_t count) {
    constexpr unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + threads - 1) / threads);

    vmm_transform<<<blocks, threads>>>(static_cast<uint32_t *>(device_ptr), count);
    const cudaError_t launch_status = cudaGetLastError();
    if (launch_status != cudaSuccess) {
        std::fprintf(stderr, "FAIL: VMM kernel launch failed: %s\n", cudaGetErrorString(launch_status));
        return false;
    }

    const cudaError_t sync_status = cudaDeviceSynchronize();
    if (sync_status != cudaSuccess) {
        std::fprintf(stderr, "FAIL: VMM kernel synchronization failed: %s\n", cudaGetErrorString(sync_status));
        return false;
    }

    return true;
}

static bool check_contents(void * device_ptr, const std::vector<uint32_t> & expected) {
    std::vector<uint32_t> actual(expected.size());
    const cudaError_t status = cudaMemcpy(
        actual.data(), device_ptr, actual.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) {
        std::fprintf(stderr, "FAIL: reading VMM kernel results failed: %s\n", cudaGetErrorString(status));
        return false;
    }

    if (actual != expected) {
        std::fprintf(stderr, "FAIL: CUDA kernel produced incorrect results through VMM pointer\n");
        return false;
    }

    return true;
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

    constexpr size_t count = 4096;
    constexpr size_t size = count * sizeof(uint32_t);

    ggml_cuda_vmm_buffer * buffer = ggml_cuda_vmm_buffer_create(0, size);
    if (!buffer) {
        std::fprintf(stderr, "FAIL: unable to create CUDA VMM buffer\n");
        return 1;
    }

    auto fail = [&](const char * message) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ggml_cuda_vmm_buffer_destroy(buffer);
        return 1;
    };

    void * const original_ptr = ggml_cuda_vmm_buffer_get_ptr(buffer);
    std::vector<uint32_t> expected(count);
    for (size_t i = 0; i < count; ++i) {
        expected[i] = static_cast<uint32_t>(i);
    }

    if (!original_ptr ||
        cudaMemcpy(original_ptr, expected.data(), size, cudaMemcpyHostToDevice) != cudaSuccess) {
        return fail("unable to initialize VMM buffer");
    }

    // Exercise the initial mapping: a real CUDA kernel must dereference the
    // address returned by the VMM allocator, not merely copy bytes to/from it.
    if (!run_kernel(original_ptr, count)) {
        return fail("kernel could not access the initially mapped VMM address");
    }
    for (auto & value : expected) {
        value = value * 3u + 7u;
    }
    if (!check_contents(original_ptr, expected)) {
        return fail("initial VMM kernel result verification failed");
    }

    // Also verify that the same virtual address remains kernel-accessible after
    // its physical allocation is released and recreated by sleep/wake.
    if (!ggml_cuda_vmm_buffer_prepare_sleep(buffer) ||
        !ggml_cuda_vmm_buffer_commit_sleep(buffer) ||
        !ggml_cuda_vmm_buffer_wake(buffer) ||
        ggml_cuda_vmm_buffer_get_ptr(buffer) != original_ptr) {
        return fail("VMM sleep/wake did not preserve the original virtual address");
    }

    if (!run_kernel(original_ptr, count)) {
        return fail("kernel could not access the restored VMM address");
    }
    for (auto & value : expected) {
        value = value * 3u + 7u;
    }
    if (!check_contents(original_ptr, expected)) {
        return fail("restored VMM kernel result verification failed");
    }

    if (!ggml_cuda_vmm_buffer_destroy(buffer)) {
        std::fprintf(stderr, "FAIL: unable to destroy CUDA VMM test buffer\n");
        return 1;
    }

    std::fprintf(stderr, "PASS: CUDA kernels can read/write VMM memory before and after wake\n");
    return 0;
}
