/*
 * cu_query.hip - Find which Compute Units (CUs) a kernel can land on.
 *
 * Launches one workgroup per CU. Each workgroup asks for the largest Local Data
 * Share (LDS) allocation a workgroup can have and keeps its CU until every
 * workgroup has started, so each one should land on a different CU. Each
 * records the two hardware registers that say where it is running.
 *
 * stdout: one CSV row per workgroup
 * stderr: the CUs found on each Accelerator Complex Die (XCD)
 */

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>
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

#define SPIN_LIMIT (1u << 20)

extern __shared__ char lds[];

__global__ void cu_query_kernel(uint32_t *out, uint32_t *arrived, uint32_t expected) {
    lds[0] = 1;

    out[blockIdx.x * 2 + 0] = __builtin_amdgcn_s_getreg(GETREG(REG_HW_ID, 0, 32));
    out[blockIdx.x * 2 + 1] = __builtin_amdgcn_s_getreg(GETREG(REG_XCC_ID, 0, 32));

    // Hold this CU until every workgroup is running. The count is read with an
    // atomic because a plain load may return a stale copy from this XCD's own
    // cache. SPIN_LIMIT keeps a failed launch from hanging.
    atomicAdd(arrived, 1u);
    for (uint32_t i = 0; i < SPIN_LIMIT && atomicAdd(arrived, 0u) < expected; i++) {}
}

int main() {
    hipDeviceProp_t prop;
    CHK(hipGetDeviceProperties(&prop, 0));

    int num_cus = prop.multiProcessorCount;
    size_t lds_bytes = prop.sharedMemPerBlock;
    fprintf(stderr, "%s (%s): %d CUs, %zu bytes of LDS per workgroup\n",
            prop.name, prop.gcnArchName, num_cus, lds_bytes);

    uint32_t *d_out, *d_arrived;
    CHK(hipMalloc(&d_out, num_cus * 2 * sizeof(uint32_t)));
    CHK(hipMalloc(&d_arrived, sizeof(uint32_t)));
    CHK(hipMemset(d_arrived, 0, sizeof(uint32_t)));

    // One work item per workgroup: s_getreg runs once per wavefront, not per lane.
    cu_query_kernel<<<num_cus, 1, lds_bytes>>>(d_out, d_arrived, num_cus);
    CHK(hipGetLastError());
    CHK(hipDeviceSynchronize());

    std::vector<uint32_t> h_out(num_cus * 2);
    CHK(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    CHK(hipFree(d_out));
    CHK(hipFree(d_arrived));

    // xcd -> (shader engine, shader array) -> CU ids seen there
    std::map<uint32_t, std::map<std::pair<uint32_t, uint32_t>, std::set<uint32_t>>> found;
    size_t distinct = 0;

    printf("workgroup,xcd,se,sh,cu,simd,wave_slot,hw_id\n");
    for (int w = 0; w < num_cus; w++) {
        uint32_t hw = h_out[w * 2 + 0];
        uint32_t xcd = h_out[w * 2 + 1] & 0xf;
        uint32_t wave_slot = hw & 0xf;
        uint32_t simd = (hw >> 4) & 0x3;
        uint32_t cu = (hw >> 8) & 0xf;
        uint32_t sh = (hw >> 12) & 0x1;
        uint32_t se = (hw >> 13) & 0x3;
        printf("%d,%u,%u,%u,%u,%u,%u,0x%08x\n", w, xcd, se, sh, cu, simd, wave_slot, hw);
        distinct += found[xcd][{se, sh}].insert(cu).second;
    }

    for (auto &[xcd, arrays] : found) {
        size_t n = 0;
        for (auto &[_, cus] : arrays) n += cus.size();
        fprintf(stderr, "xcd %u: %zu CUs\n", xcd, n);
        for (auto &[array, cus] : arrays) {
            fprintf(stderr, "  se %u sh %u:", array.first, array.second);
            for (uint32_t cu : cus) fprintf(stderr, " %u", cu);
            fprintf(stderr, "\n");
        }
    }

    if (distinct != (size_t)num_cus) {
        fprintf(stderr, "error: %d workgroups landed on %zu distinct CUs\n", num_cus, distinct);
        return 1;
    }
    return 0;
}
