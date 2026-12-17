#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>

// SM count and L2 size come from the device, not B200 constants (148 SMs, 126.5 MiB L2),
// so the grid covers every SM on sm_107 and other GPUs too.
static int32_t device_attr(cudaDeviceAttr attr) {
    int dev = 0, value = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&value, attr, dev);
    return value;
}

// Fail loudly. A launch error such as "no kernel image is available for execution on the
// device" is only reported by cudaGetLastError(); without this check the binary exits 0 and
// ncu prints "No kernels were profiled", which looks like a profiler problem.
#define CUDA_CHECK(expr)                                                         \
    do {                                                                         \
        cudaError_t status__ = (expr);                                           \
        if (status__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,        \
                    cudaGetErrorString(status__));                               \
            exit(1);                                                             \
        }                                                                        \
    } while (0)
constexpr size_t MAX_DATA_VOLUME = 2LL * 1024 * 1024 * 1024;  // 2 GB

constexpr size_t alignDataVolume(size_t factor) {
    return (MAX_DATA_VOLUME / factor) * factor;
}


// Required compile-time configs (pass via: make CTAS_PER_SM=X NUM_STAGES=Y THREADS_PER_BLOCK=Z LOAD_T=float4)
#ifndef CTAS_PER_SM
#error "CTAS_PER_SM must be defined"
#endif
#ifndef NUM_STAGES
#error "NUM_STAGES must be defined"
#endif
#ifndef THREADS_PER_BLOCK
#error "THREADS_PER_BLOCK must be defined"
#endif
#ifndef LOAD_T
#error "LOAD_T must be defined"
#endif

constexpr int32_t VECTOR_WIDTH = sizeof(LOAD_T) / sizeof(float);
constexpr int32_t LOAD_SIZE = sizeof(LOAD_T);


__global__ void asyncCopyKernel(float *arr, size_t N) {
    __shared__ LOAD_T buff[NUM_STAGES][THREADS_PER_BLOCK];

    int32_t tid = threadIdx.x;
    int32_t base = blockDim.x * blockIdx.x + threadIdx.x;
    int32_t stride = NUM_STAGES * (gridDim.x * blockDim.x);
    int32_t num_iters = ((N / VECTOR_WIDTH) - base) / stride;

    for (int32_t i = 0; i < num_iters; i++) {
        __pipeline_wait_prior(NUM_STAGES - 1);

        int32_t slot = i % NUM_STAGES;
        int32_t offset = (base + stride * i) * VECTOR_WIDTH;

        __pipeline_memcpy_async(buff[slot] + tid, arr + offset, LOAD_SIZE);  // LDGSTS
        __pipeline_commit();                                                 // LDGDEPBAR
    }

    __pipeline_wait_prior(NUM_STAGES - 1);  // DEPBAR.LE SB, NUM_STAGES-1
}


int main() {
    const int32_t NUM_SMS = device_attr(cudaDevAttrMultiProcessorCount);
    const int32_t L2_SIZE = device_attr(cudaDevAttrL2CacheSize);
    int32_t num_blks = NUM_SMS * CTAS_PER_SM;
    size_t arr_size = alignDataVolume(num_blks * NUM_STAGES * THREADS_PER_BLOCK * LOAD_SIZE);
    size_t N = arr_size / sizeof(float);

    float *arr = (float*) malloc(arr_size);
    srand((uint32_t) num_blks + LOAD_SIZE);
    for (size_t i = 0; i < N; i++) {
        arr[i] = rand();
    }

    float *d_arr;
    CUDA_CHECK(cudaMalloc(&d_arr, arr_size));
    cudaMemcpy(d_arr, arr, arr_size, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    void *flush_arr;
    cudaMalloc(&flush_arr, L2_SIZE);
    cudaMemset(flush_arr, 0xA5, L2_SIZE);
    cudaDeviceSynchronize();
    cudaFree(flush_arr);

    asyncCopyKernel<<<num_blks, THREADS_PER_BLOCK>>>(d_arr, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_arr);
    free(arr);
    return 0;
}
