#!/bin/bash
# One-node Nsight Compute (ncu) health check. Run it inside the job's container on each node:
#
#   srun -N <nodes> --ntasks-per-node=1 --gres=gpu:1 \
#     --container-image=nvidia/cuda:13.5.1-cudnn-devel-ubuntu22.04 \
#     --container-mounts=$PWD/saai-microbench-bwell:/repo bash /repo/ncu_check.sh
#
# It prints the driver's profiling setting and the tool versions, then profiles one small kernel
# (ldgsts_throughput, `make bench`) without sudo. The last line is "RESULT: PASS" or "RESULT: FAIL ...".
# The build runs in a private copy under /tmp, so many nodes can share one checkout.
set -u

repo=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d /tmp/ncu_check.XXXXXX)
cp -r "$repo/ldgsts_throughput/." "$work/"
cd "$work" || exit 1

echo "host: $(hostname)"
echo "gpu0: $(nvidia-smi --query-gpu=compute_cap,driver_version --format=csv,noheader -i 0 2>&1 | head -1) (compute_cap, driver)"
echo "uid in container: $(id -u) (0 = remapped root, otherwise your own uid)"
echo "driver setting: $(grep RmProfilingAdminOnly /proc/driver/nvidia/params 2>&1)  (0 = any user may profile)"
echo "ncu: $(ncu --version 2>&1 | tail -1)"
echo "nvcc: $(nvcc --version 2>&1 | tail -1)"
echo

out=$(make -s clean >/dev/null 2>&1; make bench 2>&1)
rc=$?
echo "$out"
echo

if grep -q ERR_NVGPUCTRPERM <<<"$out"; then
  echo "RESULT: FAIL ERR_NVGPUCTRPERM: profiling is restricted to admin users (RmProfilingAdminOnly=1)"
  exit 2
elif grep -q LibraryNotLoaded <<<"$out"; then
  echo "RESULT: FAIL ncu could not load its counter library for this GPU: ncu is too old (use CUDA 13.5+)"
  exit 3
elif grep -q 'No kernels were profiled' <<<"$out"; then
  echo "RESULT: FAIL no kernel ran (binary not built for this GPU's architecture)"
  exit 4
elif [ "$rc" -ne 0 ]; then
  echo "RESULT: FAIL make bench exited with $rc"
  exit 5
elif grep -q 'n/a' <<<"$out"; then
  echo "RESULT: FAIL ncu ran but a metric is n/a (metric not available on this GPU)"
  exit 6
elif grep -q 'sm__sass_inst_executed_op_ldgsts.sum ' <<<"$out"; then
  echo "RESULT: PASS ncu collected GPU performance counters without sudo"
  rm -rf "$work"
  exit 0
fi
echo "RESULT: FAIL no metrics in the ncu output"
exit 7
