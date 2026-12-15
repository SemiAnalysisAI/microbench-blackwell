/*
 * l2_pointer_chase.hip - Time every load of a pointer chase, from every Compute
 * Unit (CU).
 *
 * Each workgroup is one wavefront that holds one CU. It walks a linked list whose
 * nodes are one cache line apart and visited in random order, and times each load
 * with the core clock. The size of the list decides which tier answers: the
 * CU's own cache (L1, 32 KB), the L2 of its Accelerator Complex Die (XCD, 4 MB),
 * the Infinity Cache in front of the memory (256 MB), or the memory (HBM).
 *
 * The distance between two CUs is the mean, over the lines of one list, of the
 * absolute difference between their latencies to the same line (benchmark.py).
 * Which cache holds the line decides what that compares:
 *   - Every XCD has a private L2, so on a list that fits in the L2 two CUs of
 *     one XCD read the same cache, and two CUs of different XCDs read two
 *     copies. The second case compares positions inside the die, not a path
 *     between the dies.
 *   - A list larger than the L2 is answered by the Infinity Cache, which all
 *     CUs share. That is the tier in which any two CUs can be compared.
 *   No setting of the cache-control bits makes a load skip the L2: a load with
 *   sc1 set, which the manual calls "coherent cache bypass", is still answered
 *   by the L2 for a list of up to 4 MB.
 *
 * stdout: one CSV row per pass and workgroup
 * raw file: the visiting order (uint32 per node), then for every pass and
 *           workgroup the latency of each timed hop in core clock ticks (uint16)
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#define CHK(x) do { \
    hipError_t e = (x); \
    if (e != hipSuccess) { \
        fprintf(stderr, "error: %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// Line size of the L1 and L2 caches. One node per line, so every hop needs a new line.
#define LINE 128

// s_getreg operand and register numbers, as in ../tools/cu_query.hip.
#define GETREG(reg, first_bit, num_bits) ((((num_bits) - 1) << 11) | ((first_bit) << 6) | (reg))
#define REG_HW_ID  4   // CU [11:8], shader engine [14:13]
#define REG_XCC_ID 20  // XCD number [3:0]

#define SPIN_LIMIT (1u << 20)

// One timed hop, p = *p. It is a single block of assembly so that nothing but the
// load sits between the two clock reads. s_waitcnt vmcnt(0) holds the wavefront
// until the load has returned its data. s_memtime answers through the scalar
// memory path, so lgkmcnt(0) waits for both clock values.
#define TIMED(load) asm volatile( \
    "s_memtime %[t0]\n" \
    load "\n" \
    "s_waitcnt vmcnt(0)\n" \
    "s_memtime %[t1]\n" \
    "s_waitcnt lgkmcnt(0)" \
    : [p] "+v"(p), [t0] "=&s"(t0), [t1] "=&s"(t1) : : "memory")
#define LOAD(bits) "global_load_dwordx2 %[p], %[p], off " bits

// The cache-control bits of a load say which caches may answer it (CDNA 3
// instruction set manual, "Load Controls"). bits is sc0 | sc1 << 1 | nt << 2.
// With bits 8 there is no load at all, which shows what the two clock reads cost.
static __device__ __forceinline__ uint32_t hop(const char *&p, uint32_t bits) {
    uint64_t t0, t1;
    switch (bits) {
    case 0: TIMED(LOAD("")); break;
    case 1: TIMED(LOAD("sc0")); break;
    case 2: TIMED(LOAD("sc1")); break;
    case 3: TIMED(LOAD("sc0 sc1")); break;
    case 4: TIMED(LOAD("nt")); break;
    case 5: TIMED(LOAD("sc0 nt")); break;
    case 6: TIMED(LOAD("sc1 nt")); break;
    case 7: TIMED(LOAD("sc0 sc1 nt")); break;
    default: TIMED(""); break;
    }
    return t1 - t0;
}

// Sleep until *counter reaches target. The count is read with an atomic because
// a plain load may return a stale copy from this XCD's own L2. An atomic goes all
// the way to the shared memory system, so a waiting CU looks only once every 256
// sleeps of about 8000 clocks to leave the CU being timed undisturbed.
static __device__ void wait_for(uint32_t *counter, uint32_t target) {
    while (atomicAdd(counter, 0u) < target)
        for (int i = 0; i < 256; i++) __builtin_amdgcn_s_sleep(127);
}

struct Wave {
    uint32_t hw_id, xcc_id;
    uint64_t core_ticks, real_ticks;  // length of the timed hops on the core clock and on the 100 MHz clock
    const char *end;                  // node reached after the last hop
};

extern __shared__ uint16_t lds[];

// Write the list: the node at order[k] points to the node at order[k + 1].
__global__ void link_kernel(char *chain, const uint32_t *order, uint32_t links) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < links)
        *(char **)(chain + (uint64_t)order[k] * LINE) = chain + (uint64_t)order[(k + 1) % links] * LINE;
}

__global__ void chase_kernel(const char *chain, const uint32_t *order, uint32_t links,
                             uint32_t bits, uint32_t warm, uint32_t hops, uint32_t solo, uint32_t pass,
                             uint32_t num_wg, uint32_t *arrived, uint32_t *turn, uint16_t *lat, Wave *waves) {
    uint32_t wg = blockIdx.x;

    // Start only when every workgroup holds its CU. SPIN_LIMIT keeps a launch
    // that could not place them all from hanging.
    atomicAdd(arrived, 1u);
    for (uint32_t i = 0; atomicAdd(arrived, 0u) < num_wg; i++)
        if (i == SPIN_LIMIT) return;
    if (solo) wait_for(turn, wg);

    // Workgroups start evenly spaced along the list, and each pass moves every
    // workgroup to the start of the next one.
    const char *p = chain + (uint64_t)order[(uint64_t)((wg + pass) % num_wg) * links / num_wg] * LINE;

    // The untimed hops bring the list into the caches.
    for (uint32_t i = 0; i < warm; i++) hop(p, bits);

    // Latencies stay in the Local Data Share (LDS) until every CU has finished:
    // a store to global memory would go through the L2 being measured.
    uint64_t core = __builtin_amdgcn_s_memtime(), real = __builtin_amdgcn_s_memrealtime();
    for (uint32_t i = 0; i < hops; i++) lds[i] = min(hop(p, bits), 0xffffu);
    core = __builtin_amdgcn_s_memtime() - core;
    real = __builtin_amdgcn_s_memrealtime() - real;

    atomicAdd(turn, 1u);
    wait_for(turn, num_wg);

    for (uint32_t i = 0; i < hops; i++) lat[(uint64_t)wg * hops + i] = lds[i];
    waves[wg] = {__builtin_amdgcn_s_getreg(GETREG(REG_HW_ID, 0, 32)),
                 __builtin_amdgcn_s_getreg(GETREG(REG_XCC_ID, 0, 32)), core, real, p};
}

int main(int argc, char **argv) {
    if (argc != 9) {
        fprintf(stderr, "usage: %s bits list_bytes warm_hops timed_hops solo workgroups passes raw_file\n"
                        "  bits:  sc0 | sc1 << 1 | nt << 2 on the load, or 8 for no load\n"
                        "  solo:  0 all workgroups chase at once, 1 one at a time\n", argv[0]);
        return 2;
    }
    uint32_t bits = atoi(argv[1]);
    uint64_t bytes = strtoull(argv[2], nullptr, 0);
    uint32_t warm = atoi(argv[3]), hops = atoi(argv[4]), solo = atoi(argv[5]);
    uint32_t num_wg = atoi(argv[6]), passes = atoi(argv[7]);
    uint32_t links = bytes / LINE;

    hipDeviceProp_t prop;
    CHK(hipGetDeviceProperties(&prop, 0));
    size_t lds_bytes = prop.sharedMemPerBlock;
    fprintf(stderr, "%s (%s) on PCI bus %02x: %d CUs, %zu bytes of LDS per workgroup\n",
            prop.name, prop.gcnArchName, prop.pciBusID, prop.multiProcessorCount, lds_bytes);
    if (hops * sizeof(uint16_t) > lds_bytes) {
        fprintf(stderr, "error: %u timed hops do not fit in the LDS\n", hops);
        return 1;
    }

    std::vector<uint32_t> order(links);
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937 rng(42);
    std::shuffle(order.begin(), order.end(), rng);

    char *d_chain;
    uint32_t *d_order, *d_arrived, *d_turn;
    uint16_t *d_lat;
    Wave *d_waves;
    CHK(hipMalloc(&d_chain, bytes));
    CHK(hipMalloc(&d_order, links * sizeof(uint32_t)));
    CHK(hipMalloc(&d_arrived, sizeof(uint32_t)));
    CHK(hipMalloc(&d_turn, sizeof(uint32_t)));
    CHK(hipMalloc(&d_lat, (size_t)num_wg * hops * sizeof(uint16_t)));
    CHK(hipMalloc(&d_waves, num_wg * sizeof(Wave)));
    CHK(hipMemcpy(d_order, order.data(), links * sizeof(uint32_t), hipMemcpyHostToDevice));
    link_kernel<<<(links + 255) / 256, 256>>>(d_chain, d_order, links);
    CHK(hipGetLastError());

    FILE *raw = fopen(argv[8], "wb");
    if (!raw) { perror(argv[8]); return 1; }
    fwrite(order.data(), sizeof(uint32_t), links, raw);

    std::vector<uint16_t> h_lat((size_t)num_wg * hops);
    std::vector<Wave> h_waves(num_wg);
    printf("pass,workgroup,xcd,se,cu,start,core_ticks,real_ticks\n");
    for (uint32_t pass = 0; pass < passes; pass++) {
        CHK(hipMemset(d_arrived, 0, sizeof(uint32_t)));
        CHK(hipMemset(d_turn, 0, sizeof(uint32_t)));
        CHK(hipMemset(d_waves, 0xff, num_wg * sizeof(Wave)));

        // One work item per workgroup, and the whole LDS so that no second
        // workgroup fits on the same CU.
        chase_kernel<<<num_wg, 1, lds_bytes>>>(d_chain, d_order, links, bits, warm, hops, solo, pass,
                                               num_wg, d_arrived, d_turn, d_lat, d_waves);
        CHK(hipGetLastError());
        CHK(hipDeviceSynchronize());
        CHK(hipMemcpy(h_lat.data(), d_lat, h_lat.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        CHK(hipMemcpy(h_waves.data(), d_waves, num_wg * sizeof(Wave), hipMemcpyDeviceToHost));
        fwrite(h_lat.data(), sizeof(uint16_t), h_lat.size(), raw);

        std::set<uint32_t> cus;
        for (uint32_t wg = 0; wg < num_wg; wg++) {
            const Wave &w = h_waves[wg];
            uint32_t xcd = w.xcc_id & 0xf, se = (w.hw_id >> 13) & 0x3, cu = (w.hw_id >> 8) & 0xf;
            // Position in order[] of the first timed hop. The list is a ring, so
            // the node after the last hop tells whether every load returned the right pointer.
            uint64_t start = ((uint64_t)((wg + pass) % num_wg) * links / num_wg + warm) % links;
            if (bits < 8 && w.end != d_chain + (uint64_t)order[(start + hops) % links] * LINE) {
                fprintf(stderr, "error: pass %u workgroup %u did not end where the list leads\n", pass, wg);
                return 1;
            }
            printf("%u,%u,%u,%u,%u,%llu,%llu,%llu\n", pass, wg, xcd, se, cu, (unsigned long long)start,
                   (unsigned long long)w.core_ticks, (unsigned long long)w.real_ticks);
            cus.insert(xcd << 8 | se << 4 | cu);
        }
        if (cus.size() != num_wg) {
            fprintf(stderr, "error: pass %u: %u workgroups landed on %zu distinct CUs\n", pass, num_wg, cus.size());
            return 1;
        }
    }
    fclose(raw);
    return 0;
}
