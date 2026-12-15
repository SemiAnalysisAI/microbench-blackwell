ARCH ?= gfx950

# Defaults: v_mfma_f32_32x32x16_bf16 with every operand element 1.0.
# benchmark.py passes these for each instruction in mfma.py.
OP ?= mfma_f32_32x32x16_bf16
OP_ARGS ?= 0,0,0
A_ELEM ?= __bf16
A_LEN ?= 8
C_ELEM ?= float
C_LEN ?= 16
DATA ?= 0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80,0x3f803f80
LANE_BITS ?= 0
# Independent accumulator chains per wavefront.
CHAINS ?= 2

HIPCC := hipcc --offload-arch=$(ARCH) -O3 -std=c++17 \
         -DOP=$(OP) -DOP_ARGS=$(OP_ARGS) -DA_ELEM=$(A_ELEM) -DA_LEN=$(A_LEN) \
         -DC_ELEM=$(C_ELEM) -DC_LEN=$(C_LEN) -DDATA=$(DATA) -DLANE_BITS=$(LANE_BITS) -DNUM_CHAINS=$(CHAINS)

mfma_tput: mfma_tput.hip mfma.h
	$(HIPCC) -o $@ $<

# Device assembly, to check what the timed loop contains.
asm: mfma_tput.hip mfma.h
	$(HIPCC) --cuda-device-only -S -o mfma_tput.s $<

clean:
	rm -f mfma_tput mfma_tput.s

.PHONY: asm clean
