"""The gfx950 MFMA instructions and the build flags that select each one.

Shared by mfma_throughput/benchmark.py and mfma_latency/benchmark.py.
"""

import random
import re

# Peak FLOPs per clock per CU from Table 1 of AMD's "Introducing AMD CDNA 4
# Architecture" white paper. The table prints 16834 for MXFP6 and MXFP4; its
# 10 PF peak over 256 CUs at 2.4 GHz is 16384.
PEAK = {'f64': 128, 'f32': 256, 'f16': 4096, 'bf16': 4096, 'i8': 8192,
        'fp8': 8192, 'bf8': 8192, 'fp6': 16384, 'bf6': 16384, 'fp4': 16384}

# Element encoding per format: (bits, encoding of 1.0, exponent field mask).
ELEM = {
    'f64': (64, 0x3ff0000000000000, 0x7ff0000000000000),
    'f32': (32, 0x3f800000, 0x7f800000),
    'f16': (16, 0x3c00, 0x7c00),
    'bf16': (16, 0x3f80, 0x7f80),
    'i8': (8, 0x01, 0x00),
    'fp8': (8, 0x38, 0x78),   # E4M3
    'bf8': (8, 0x3c, 0x7c),   # E5M2
    'fp6': (6, 0x08, 0x18),   # E2M3
    'bf6': (6, 0x0c, 0x1c),   # E3M2
    'fp4': (4, 0x2, 0x6),     # E2M1
}

SIZEOF = {'_Float16': 2, '__bf16': 2, 'short': 2, 'int': 4, 'long': 8, 'float': 4, 'double': 8}

# The cbsz and blgp arguments of the f8f6f4 builtins select each operand's format.
F8F6F4 = {'fp8': 0, 'bf8': 1, 'fp6': 2, 'bf6': 3, 'fp4': 4}

# A scale of 2^0 in every byte: the scaled instructions read one E8M0 exponent
# byte per lane from a register.
SCALE_ONE = '0x7f7f7f7f'


def op(instr, builtin, a_elem, a_len, c_len, fmt_a, fmt_b=None, args='0,0,0', label=None):
    """One instruction: its assembler mnemonic, its builtin, and the builtin's types.

    a_elem, a_len: element type and count of the A and B arguments.
    c_len: 32-bit accumulator registers (64-bit for F64).
    """
    out, k = re.search(r'_([fi]\d\d)_\d+x\d+x(\d+)_', instr).groups()
    return {
        'instr': instr, 'fmt': label or fmt_a, 'builtin': builtin, 'args': args,
        'a_elem': a_elem, 'a_len': a_len, 'fmt_a': fmt_a, 'fmt_b': fmt_b or fmt_a,
        'c_elem': {'f32': 'float', 'i32': 'int', 'f64': 'double'}[out], 'c_len': c_len,
        'k': int(k),
        # FLOPs per instruction: 2 * M * N * K, a multiply and an add for each of
        # the K terms of each of the M * N outputs. A wavefront's accumulator
        # holds c_len * 64 outputs. That is M * N, or several M * N blocks for
        # the mnemonics with a block count (4b is 4 blocks).
        'flops': 2 * c_len * 64 * int(k),
        'peak': PEAK[fmt_a],
    }


OPS = [
    # CDNA 4 additions
    op('v_mfma_f32_16x16x32_f16', 'mfma_f32_16x16x32_f16', '_Float16', 8, 4, 'f16'),
    op('v_mfma_f32_32x32x16_f16', 'mfma_f32_32x32x16_f16', '_Float16', 8, 16, 'f16'),
    op('v_mfma_f32_16x16x32_bf16', 'mfma_f32_16x16x32_bf16', '__bf16', 8, 4, 'bf16'),
    op('v_mfma_f32_32x32x16_bf16', 'mfma_f32_32x32x16_bf16', '__bf16', 8, 16, 'bf16'),
    op('v_mfma_i32_16x16x64_i8', 'mfma_i32_16x16x64_i8', 'int', 4, 4, 'i8'),
    op('v_mfma_i32_32x32x32_i8', 'mfma_i32_32x32x32_i8', 'int', 4, 16, 'i8'),
    # FP16 and BF16 from earlier CDNA generations
    op('v_mfma_f32_16x16x16_f16', 'mfma_f32_16x16x16f16', '_Float16', 4, 4, 'f16'),
    op('v_mfma_f32_32x32x8_f16', 'mfma_f32_32x32x8f16', '_Float16', 4, 16, 'f16'),
    op('v_mfma_f32_16x16x4_4b_f16', 'mfma_f32_16x16x4f16', '_Float16', 4, 16, 'f16'),
    op('v_mfma_f32_32x32x4_2b_f16', 'mfma_f32_32x32x4f16', '_Float16', 4, 32, 'f16'),
    op('v_mfma_f32_4x4x4_16b_f16', 'mfma_f32_4x4x4f16', '_Float16', 4, 4, 'f16'),
    op('v_mfma_f32_16x16x16_bf16', 'mfma_f32_16x16x16bf16_1k', 'short', 4, 4, 'bf16'),
    op('v_mfma_f32_32x32x8_bf16', 'mfma_f32_32x32x8bf16_1k', 'short', 4, 16, 'bf16'),
    op('v_mfma_f32_16x16x4_4b_bf16', 'mfma_f32_16x16x4bf16_1k', 'short', 4, 16, 'bf16'),
    op('v_mfma_f32_32x32x4_2b_bf16', 'mfma_f32_32x32x4bf16_1k', 'short', 4, 32, 'bf16'),
    op('v_mfma_f32_4x4x4_16b_bf16', 'mfma_f32_4x4x4bf16_1k', 'short', 4, 4, 'bf16'),
    # FP8 from CDNA 3
    *[op(f'v_mfma_f32_{shape}_{a}_{b}', f'mfma_f32_{shape}_{a}_{b}', 'long', 1, c_len, a, b, label=f'{a}x{b}')
      for shape, c_len in (('16x16x32', 4), ('32x32x16', 16)) for a in ('fp8', 'bf8') for b in ('fp8', 'bf8')],
    # INT8 from earlier generations
    op('v_mfma_i32_16x16x32_i8', 'mfma_i32_16x16x32_i8', 'long', 1, 4, 'i8'),
    op('v_mfma_i32_32x32x16_i8', 'mfma_i32_32x32x16_i8', 'long', 1, 16, 'i8'),
    op('v_mfma_i32_16x16x4_4b_i8', 'mfma_i32_16x16x4i8', 'int', 1, 16, 'i8'),
    op('v_mfma_i32_32x32x4_2b_i8', 'mfma_i32_32x32x4i8', 'int', 1, 32, 'i8'),
    op('v_mfma_i32_4x4x4_16b_i8', 'mfma_i32_4x4x4i8', 'int', 1, 4, 'i8'),
    # FP32 and FP64
    op('v_mfma_f32_16x16x4_f32', 'mfma_f32_16x16x4f32', 'float', 1, 4, 'f32'),
    op('v_mfma_f32_32x32x2_f32', 'mfma_f32_32x32x2f32', 'float', 1, 16, 'f32'),
    op('v_mfma_f32_16x16x1_4b_f32', 'mfma_f32_16x16x1f32', 'float', 1, 16, 'f32'),
    op('v_mfma_f32_32x32x1_2b_f32', 'mfma_f32_32x32x1f32', 'float', 1, 32, 'f32'),
    op('v_mfma_f32_4x4x1_16b_f32', 'mfma_f32_4x4x1f32', 'float', 1, 4, 'f32'),
    op('v_mfma_f64_16x16x4_f64', 'mfma_f64_16x16x4f64', 'double', 1, 4, 'f64'),
    op('v_mfma_f64_4x4x4_4b_f64', 'mfma_f64_4x4x4f64', 'double', 1, 1, 'f64'),
    # MX formats. One builtin covers both forms: a zero scale argument emits
    # v_mfma_f32_*_f8f6f4 and a scale register emits v_mfma_scale_f32_*_f8f6f4.
    *[op(f"v_mfma{'_scale' if scale != '0' else ''}_f32_{shape}_f8f6f4", f'mfma_scale_f32_{shape}_f8f6f4',
         'int', 8, c_len, f, args=f'{F8F6F4[f]},{F8F6F4[f]},0,{scale},0,{scale}')
      for shape, c_len in (('16x16x128', 4), ('32x32x64', 16)) for scale in ('0', SCALE_ONE) for f in F8F6F4],
]


def operand_words(fmt, nbytes, data, rng):
    """32-bit words of one operand register group filled with `fmt` elements."""
    bits, one, exp_mask = ELEM[fmt]
    count = nbytes * 8 // bits
    if data == 'zero':
        elems = [0] * count
    elif data == 'lane_bits':
        elems = [(1 << bits) - 1 & ~exp_mask] * count
    elif data in ('const', 'rand'):
        elems = [one] * count
    else:
        elems = [(rng.getrandbits(bits) & ~exp_mask) | (one & exp_mask) for _ in range(count)]
    value = sum(e << (bits * i) for i, e in enumerate(elems))
    return [(value >> (32 * i)) & 0xffffffff for i in range(nbytes // 4)]


def make_vars(o, data):
    """make variables that build the kernel for instruction `o`.

    data: 'zero'; 'const', every element 1.0; 'alt', four different random
    operands, so A and B change on every MFMA, but all 64 lanes of an operand
    are the same; 'rand', the same with every lane different. Random elements
    have a random sign and mantissa under the exponent of 1.0, so each is a
    normal number in [1, 2) or (-2, -1], never zero, denormal, Inf or NaN.
    Random INT8 elements take any value.
    """
    rng = random.Random(o['instr'] + o['fmt'])
    nbytes = SIZEOF[o['a_elem']] * o['a_len']
    formats = (o['fmt_a'], o['fmt_b']) * 2
    words = [w for fmt in formats for w in operand_words(fmt, nbytes, data, rng)]
    lane_bits = [w for fmt in formats for w in operand_words(fmt, nbytes, 'lane_bits', rng)] if data == 'rand' else [0]
    return [
        f"OP={o['builtin']}", f"OP_ARGS={o['args']}",
        f"A_ELEM={o['a_elem']}", f"A_LEN={o['a_len']}",
        f"C_ELEM={o['c_elem']}", f"C_LEN={o['c_len']}",
        'DATA=' + ','.join(f'0x{w:08x}' for w in words),
        'LANE_BITS=' + ','.join(f'0x{w:08x}' for w in lane_bits),
    ]


def select(pattern):
    """Instructions whose 'instr fmt' matches the regular expression."""
    return [o for o in OPS if re.search(pattern, f"{o['instr']} {o['fmt']}")]
