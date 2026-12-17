# SASS for Hopper and Blackwell (sm_90, sm_100, sm_103) and for sm_107.
# sm_107 needs CUDA 13.5 or newer: nvcc and ncu in the nvidia/cuda:13.2 image do not support it.
NVCCFLAGS := -std=c++17 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 -gencode arch=compute_103,code=sm_103 -gencode arch=compute_107,code=sm_107

# Compute capability of GPU 0 without the dot (90, 100, 103, 107, ...); empty without nvidia-smi.
GPU_CC := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0 2>/dev/null | head -1 | tr -d '. \r')

# DRAM read bandwidth. On CC 10.7 ncu has no dram__bytes_read (it reports "(!) n/a");
# the same counter is dram__bytes_op_read there. Older chips keep dram__bytes_read.
ifeq ($(GPU_CC),107)
  DRAM_READ_METRIC := dram__bytes_op_read.sum.per_second
else
  DRAM_READ_METRIC := dram__bytes_read.sum.per_second
endif

# Config (override via: make CTAS_PER_SM=2 NUM_STAGES=3 THREADS_PER_BLOCK=256 LOAD_T=float4)
CTAS_PER_SM ?= 1
NUM_STAGES ?= 1
THREADS_PER_BLOCK ?= 128
LOAD_T ?= float4
LDGSTS_DEFINE = -DCTAS_PER_SM=$(CTAS_PER_SM) -DNUM_STAGES=$(NUM_STAGES) -DTHREADS_PER_BLOCK=$(THREADS_PER_BLOCK) -DLOAD_T=$(LOAD_T)

all: ldgsts_tput.out ldgsts_tput.ptx

ldgsts_tput.out: ldgsts_tput.cu
	nvcc $(NVCCFLAGS) $(LDGSTS_DEFINE) -o $@ $<

ldgsts_tput.ptx: ldgsts_tput.cu
	nvcc $(NVCCFLAGS) $(LDGSTS_DEFINE) -ptx -o $@ $<

bench: ldgsts_tput.out
	ncu --clock-control none --metrics $(DRAM_READ_METRIC),sm__cycles_elapsed.avg,sm__sass_inst_executed_op_ldgsts.sum,sm__sass_inst_executed_op_ldgsts.sum.per_cycle_elapsed ./ldgsts_tput.out

clean:
	rm -f *.ptx *.out
