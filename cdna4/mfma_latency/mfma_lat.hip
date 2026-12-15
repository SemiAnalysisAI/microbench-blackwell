/*
 * mfma_lat.hip - MFMA latency in clock ticks per instruction.
 *
 * MFMA has no completion signal, so latency is read off a dependent chain: one
 * wavefront on one Compute Unit (CU) runs MFMAs back to back, each taking the
 * previous one's result as its accumulator, between two reads of the clock
 * counter. Ticks grow linearly with the number of MFMAs and the slope is the
 * latency. The same code with 2, 3, ... independent accumulators interleaved
 * shows how many MFMAs the pipeline holds in flight.
 *
 * stdout: one CSV row per kernel launch: chains,mfmas,repeat,ticks,result
 */

#include "../mfma_throughput/mfma.h"
#include <cstdio>
#include <cstdlib>

#define CHK(x) do { \
    hipError_t e = (x); \
    if (e != hipSuccess) { \
        fprintf(stderr, "error: %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

#define REPEATS 25

// An empty assembly statement that takes and returns a value in a vector
// register. The compiler treats it as opaque, so nothing that produces or uses
// the value can move across it. MFMAs have no side effects, and without a fence
// on each side the compiler schedules them after both counter reads.
template <class T>
__device__ __forceinline__ void pin(T &x) { asm volatile("" : "+v"(x)); }
template <class T, int N>
__device__ __forceinline__ void pin(T (&x)[N]) { for (T &e : x) pin(e); }
template <class... T>
__device__ __forceinline__ void fence(T &...x) { (pin(x), ...); }

template <int CHAINS, int MFMAS>
__global__ void chain_kernel(uint64_t *ticks, C_ELEM *result) {
    A_T a[2] = {operand(0), operand(2)}, b[2] = {operand(1), operand(3)};
    C_T c[CHAINS] = {};
    result += threadIdx.x;
    // Fences keep everything else out of the timed interval: operands and store
    // addresses are in registers before it, and the results are read after it.
    fence(a, b, c, ticks, result);

    // s_memtime reads the counter of the clock that drives the CU. The read
    // itself takes a few ticks; MFMAS = 0 measures that cost alone.
    uint64_t t0 = __builtin_amdgcn_s_memtime();
    fence(c);
    mfma_run<CHAINS, MFMAS>(a, b, c);
    fence(c);
    uint64_t t1 = __builtin_amdgcn_s_memtime();
    fence(c);

    // One element of the sum of the accumulators keeps every MFMA alive: the
    // compiler cannot drop part of an instruction. A single store also needs a
    // single address, which is in a register before the timed interval.
    C_T sum = c[0];
    for (int k = 1; k < CHAINS; k++) sum += c[k];
    __builtin_memcpy(result, &sum, sizeof *result);
    *ticks = t1 - t0;
}

template <int CHAINS, int MFMAS>
void measure(uint64_t *d_ticks, C_ELEM *d_result) {
    for (int repeat = 0; repeat < REPEATS; repeat++) {
        chain_kernel<CHAINS, MFMAS><<<1, 64>>>(d_ticks, d_result);
        CHK(hipGetLastError());
        uint64_t ticks;
        C_ELEM result;  // lane 0: K * MFMAS when every input element is 1.0
        CHK(hipMemcpy(&ticks, d_ticks, sizeof ticks, hipMemcpyDeviceToHost));
        CHK(hipMemcpy(&result, d_result, sizeof result, hipMemcpyDeviceToHost));
        printf("%d,%d,%d,%llu,%.17g\n", CHAINS, MFMAS, repeat, (unsigned long long)ticks, (double)result);
    }
}

// Every chain count below divides every length, so all chains are equally long.
template <int CHAINS>
void sweep(uint64_t *d_ticks, C_ELEM *d_result) {
    // A wavefront has 256 vector registers per lane. With more than 64 of them
    // in accumulators the compiler starts to keep some in memory instead, and
    // the timed interval would then include loads and stores.
    if (CHAINS * C_LEN > 64) return;
    measure<CHAINS, 0>(d_ticks, d_result);
    measure<CHAINS, 120>(d_ticks, d_result);
    measure<CHAINS, 240>(d_ticks, d_result);
    measure<CHAINS, 480>(d_ticks, d_result);
    measure<CHAINS, 960>(d_ticks, d_result);
}

int main() {
    hipDeviceProp_t prop;
    CHK(hipGetDeviceProperties(&prop, 0));
    fprintf(stderr, "%s (%s) at PCI %04x:%02x:%02x\n", prop.name, prop.gcnArchName,
            prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);

    uint64_t *d_ticks;
    C_ELEM *d_result;
    CHK(hipMalloc(&d_ticks, sizeof(uint64_t)));
    CHK(hipMalloc(&d_result, 64 * sizeof(C_ELEM)));

    sweep<1>(d_ticks, d_result);
    sweep<2>(d_ticks, d_result);
    sweep<3>(d_ticks, d_result);
    sweep<4>(d_ticks, d_result);
    sweep<6>(d_ticks, d_result);
    return 0;
}
