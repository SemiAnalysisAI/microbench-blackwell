/*
 * mfma_tput.hip - MFMA throughput under sustained load.
 *
 * One workgroup per Compute Unit (CU) runs MFMAs back to back for a fixed wall
 * time. Each workgroup asks for the largest Local Data Share (LDS) allocation
 * a workgroup can have, which keeps it alone on its CU, so the block size sets
 * the number of wavefronts per CU. Every wavefront counts the MFMAs it issues
 * and stamps the count with both of the GPU's time counters at regular
 * intervals, which gives the MFMA rate and the clock frequency under load.
 *
 * A CU has four SIMDs, each with its own matrix pipe. When two wavefronts
 * share a SIMD the older one gets the pipe and the other mostly waits, so
 * wavefronts do not make equal progress and the host adds up their counts over
 * common windows of wall time.
 *
 * usage: mfma_tput <workgroups> <wavefronts per workgroup> <XCD mask> <seconds>
 * stdout: one CSV row per sample interval (columns in main)
 */

#include "mfma.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <vector>

#define CHK(x) do { \
    hipError_t e = (x); \
    if (e != hipSuccess) { \
        fprintf(stderr, "error: %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// s_getreg copies bits out of a hardware register. Its operand packs the
// register number in bits [5:0], the first bit to read in [10:6], and the number
// of bits minus one in [15:11]. Numbers and fields below are the ones in ROCm's
// hip/amd_detail/amd_device_functions.h for gfx942 and gfx950.
#define GETREG(reg, first_bit, num_bits) ((((num_bits) - 1) << 11) | ((first_bit) << 6) | (reg))
#define REG_HW_ID  4   // wave slot [3:0], SIMD [5:4], CU [11:8], shader array [12], shader engine [14:13]
#define REG_XCC_ID 20  // XCD number [3:0]

#define SAMPLES 20          // sample intervals per run
#define RUN_MFMAS 240       // MFMAs between loop branches; every chain count used divides it
#define RUNS_PER_CHECK 256  // runs between looks at the wall time

// s_memrealtime counts a constant 100 MHz clock.
#define REALTIME_HZ 1e8

struct Sample { uint64_t checks, ticks, realtime; };

extern __shared__ char lds[];

__global__ void load_kernel(Sample *samples, uint32_t *where, C_T *result, uint64_t interval, uint32_t xcd_mask) {
    lds[0] = 1;

    uint32_t wave = blockIdx.x * (blockDim.x / 64) + threadIdx.x / 64;
    uint32_t xcd = __builtin_amdgcn_s_getreg(GETREG(REG_XCC_ID, 0, 4));
    where[wave] = xcd << 16 | __builtin_amdgcn_s_getreg(GETREG(REG_HW_ID, 0, 15));
    // To load one Accelerator Complex Die (XCD), workgroups on the others leave.
    if (!(xcd_mask >> xcd & 1)) return;

    A_T a[2] = {operand(0), operand(2)}, b[2] = {operand(1), operand(3)};
    C_T c[NUM_CHAINS] = {};

    // s_memtime counts ticks of the clock that drives the CU, which slows under
    // load. s_memrealtime does not, so ticks per unit of it is the frequency.
    Sample *out = samples + wave * (SAMPLES + 1);
    uint64_t checks = 0, start = __builtin_amdgcn_s_memrealtime();
    out[0] = {0, __builtin_amdgcn_s_memtime(), start};
    for (uint32_t s = 1; s <= SAMPLES; s++) {
        while (__builtin_amdgcn_s_memrealtime() - start < s * interval) {
            for (uint32_t i = 0; i < RUNS_PER_CHECK; i++) mfma_run<NUM_CHAINS, RUN_MFMAS>(a, b, c);
            checks++;
        }
        out[s] = {checks, __builtin_amdgcn_s_memtime(), __builtin_amdgcn_s_memrealtime()};
    }

    // Store every accumulator so no MFMA is dead code.
    C_T sum = c[0];
    for (int k = 1; k < NUM_CHAINS; k++) sum += c[k];
    result[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

struct Point { double mfmas, ticks; };

// A wavefront's MFMA count and tick counter at realtime t, by linear
// interpolation between its samples. Before its first sample the wavefront had
// issued nothing, but the clock was already counting.
Point at(const Sample *p, double t) {
    int k = 1;
    while (k < SAMPLES && p[k].realtime < t) k++;
    double f = (t - p[k - 1].realtime) / (p[k].realtime - p[k - 1].realtime);
    double ticks = p[k - 1].ticks + f * (p[k].ticks - p[k - 1].ticks);
    f = std::max(f, 0.0);
    return {(p[k - 1].checks + f * (p[k].checks - p[k - 1].checks)) * RUNS_PER_CHECK * RUN_MFMAS, ticks};
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <workgroups> <wavefronts per workgroup> <XCD mask> <seconds>\n", argv[0]);
        return 1;
    }
    int groups = atoi(argv[1]), waves_per_group = atoi(argv[2]);
    uint32_t xcd_mask = strtoul(argv[3], nullptr, 0);
    double seconds = atof(argv[4]);
    int waves = groups * waves_per_group;

    hipDeviceProp_t prop;
    CHK(hipGetDeviceProperties(&prop, 0));
    fprintf(stderr, "%s (%s) at PCI %04x:%02x:%02x\n", prop.name, prop.gcnArchName,
            prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);

    Sample *d_samples;
    uint32_t *d_where;
    C_T *d_result;
    CHK(hipMalloc(&d_samples, waves * (SAMPLES + 1) * sizeof(Sample)));
    CHK(hipMalloc(&d_where, waves * sizeof(uint32_t)));
    CHK(hipMalloc(&d_result, waves * 64 * sizeof(C_T)));

    uint64_t interval = seconds / SAMPLES * REALTIME_HZ;
    auto wall = std::chrono::system_clock::now();
    auto host_start = std::chrono::steady_clock::now();
    load_kernel<<<groups, 64 * waves_per_group, prop.sharedMemPerBlock>>>(
        d_samples, d_where, d_result, interval, xcd_mask);
    CHK(hipGetLastError());
    CHK(hipDeviceSynchronize());
    double host_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - host_start).count();

    std::vector<Sample> samples(waves * (SAMPLES + 1));
    std::vector<uint32_t> where(waves);
    CHK(hipMemcpy(samples.data(), d_samples, samples.size() * sizeof(Sample), hipMemcpyDeviceToHost));
    CHK(hipMemcpy(where.data(), d_where, where.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));

    // Where the loaded wavefronts ran: distinct CUs, and wavefronts on each SIMD of each CU.
    std::vector<int> loaded;
    std::set<uint32_t> cus;
    std::map<uint32_t, int> per_simd;
    double begin = 1e300;  // realtime at which the first wavefront started
    for (int w = 0; w < waves; w++) {
        if (!(xcd_mask >> (where[w] >> 16) & 1)) continue;
        loaded.push_back(w);
        begin = std::min(begin, double(samples[w * (SAMPLES + 1)].realtime));
        cus.insert(where[w] >> 8);                         // XCD, shader engine, shader array, CU
        per_simd[where[w] >> 8 << 2 | (where[w] >> 4 & 3)]++;  // the same plus SIMD
    }
    auto [simd_min, simd_max] = std::minmax_element(
        per_simd.begin(), per_simd.end(), [](auto &x, auto &y) { return x.second < y.second; });

    // One loaded wavefront's MFMA count and lane 0 of its result. With every
    // operand element 1.0 the result is K times the count.
    double wave0_mfmas = double(samples[loaded[0] * (SAMPLES + 1) + SAMPLES].checks) * RUNS_PER_CHECK * RUN_MFMAS;
    C_ELEM wave0_result;
    CHK(hipMemcpy(&wave0_result, d_result + loaded[0] * 64, sizeof wave0_result, hipMemcpyDeviceToHost));

    printf("sample,end_s,mfma_per_s,mfma_per_tick,clock_min_hz,clock_median_hz,clock_max_hz,"
           "cus,simds,waves_per_simd_min,waves_per_simd_max,host_s,launch_unix_s,wave0_mfmas,wave0_result\n");
    for (int s = 1; s <= SAMPLES; s++) {
        double mfma_per_s = 0, mfma_per_tick = 0;
        std::vector<double> clock_hz;
        for (int w : loaded) {
            Sample *p = &samples[w * (SAMPLES + 1)];
            Point from = at(p, begin + (s - 1) * double(interval)), to = at(p, begin + s * double(interval));
            mfma_per_s += (to.mfmas - from.mfmas) / (interval / REALTIME_HZ);
            // Each wavefront's rate is taken against its own CU's clock: the XCDs need not run in step.
            mfma_per_tick += (to.mfmas - from.mfmas) / (to.ticks - from.ticks);
            clock_hz.push_back((to.ticks - from.ticks) / (interval / REALTIME_HZ));
        }
        std::sort(clock_hz.begin(), clock_hz.end());
        printf("%d,%.4f,%.6e,%.6f,%.0f,%.0f,%.0f,%zu,%zu,%d,%d,%.4f,%.3f,%.0f,%.17g\n",
               s, s * interval / REALTIME_HZ, mfma_per_s, mfma_per_tick,
               clock_hz.front(), clock_hz[clock_hz.size() / 2], clock_hz.back(),
               cus.size(), per_simd.size(), simd_min->second, simd_max->second, host_s,
               std::chrono::duration<double>(wall.time_since_epoch()).count(), wave0_mfmas, (double)wave0_result);
    }
    return 0;
}
