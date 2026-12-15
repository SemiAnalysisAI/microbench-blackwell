/*
 * mfma.h - The Matrix Fused Multiply-Add (MFMA) instruction under test.
 *
 * Shared by mfma_throughput and mfma_latency. The instruction is chosen at
 * build time; mfma.py lists every choice and the flags for each:
 *
 *   OP             builtin name without the __builtin_amdgcn_ prefix
 *   OP_ARGS        the builtin's arguments after A, B and C
 *   A_ELEM, A_LEN  element type and elements per lane of the A and B operands
 *   C_ELEM, C_LEN  the same for the accumulator C
 *   DATA           32-bit words of four operands: A0, B0, A1, B1
 *   LANE_BITS      the bits of those words that differ from lane to lane
 */

#include <hip/hip_runtime.h>
#include <cstdint>

template <class E, int N> struct vec { typedef E type __attribute__((ext_vector_type(N))); };
template <class E> struct vec<E, 1> { typedef E type; };  // the F32 and F64 builtins take scalars
typedef vec<A_ELEM, A_LEN>::type A_T;
typedef vec<C_ELEM, C_LEN>::type C_T;

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define MFMA CAT(__builtin_amdgcn_, OP)

// An MFMA reads a matrix out of one register group: each of the 64 lanes holds
// a few of its elements. DATA gives every lane the same elements. The bits set
// in LANE_BITS are then flipped by a hash of the lane number, so that all 64
// lanes differ and the multipliers see a full matrix of different values. The
// operands are built in registers and the timed code never touches memory.
__device__ inline A_T operand(int i) {
    const int WORDS = sizeof(A_T) / 4;
    uint32_t words[4][WORDS] = {DATA};
    const uint32_t lane_bits[4][WORDS] = {LANE_BITS};
    for (int j = 0; j < WORDS; j++) {
        uint32_t h = ((threadIdx.x * 4 + i) * WORDS + j + 1) * 0x9e3779b1u;
        h = (h ^ h >> 15) * 0x85ebca77u;
        words[i][j] ^= (h ^ h >> 13) & lane_bits[i][j];
    }
    A_T x;
    __builtin_memcpy(&x, words[i], sizeof x);
    return x;
}

// MFMAS instructions back to back as straight-line code, with nothing between
// them. They rotate over CHAINS accumulators and each accumulator feeds only
// its own next MFMA, so CHAINS = 1 is one dependent chain and larger values
// interleave independent chains. Successive MFMAs alternate between the two
// operand pairs, which changes the bits the multipliers see on every
// instruction when the pairs differ.
template <int CHAINS, int MFMAS>
__device__ __forceinline__ void mfma_run(const A_T *a, const A_T *b, C_T *c) {
#pragma unroll
    for (int i = 0; i < MFMAS; i++)
        c[i % CHAINS] = MFMA(a[i & 1], b[i & 1], c[i % CHAINS], OP_ARGS);
}
