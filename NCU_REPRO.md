# ncu (Nsight Compute) on sm_107: permission repro and checks

Branch `ncu-test-sm107`, built on `ncu-test` (the repro used in April 2026 to enable ncu on the
B300, GB300 and H100 clusters). It adds what sm_107 (compute capability 10.7) needs. It also adds a
one-command check per node and the logs from our runs (`ncu_repro_logs/`).

## Result (2026-12-17, all 18 compute nodes of the sm_107 cluster)

**ncu works for non-admin users. There is no permission problem, and ERR_NVGPUCTRPERM does not occur.**

| Check | Result | Log |
|---|---|---|
| `RmProfilingAdminOnly` in `/proc/driver/nvidia/params` | `0` on 18 of 18 nodes (any user may profile) | `00_` |
| `ncu_check.sh` (ncu 2026.4.1, CUDA 13.5.1 image), 3 nodes at once | PASS on 3 of 3 | `01_` |
| `make bench` (ldgsts, DRAM + SM counters) | PASS | `02_` |
| same, as the user's own non-root uid (`--no-container-remap-root`) | PASS | `03_` |
| `make prof` (umma, tcgen05 `utcmma` counters, sm_107a) | PASS | `04_` |
| ERR_NVGPUCTRPERM | not seen on any node or in any run | `09_` is a labelled B200 reference |

What does fail on this cluster are four other problems. Each can look like "no ncu access", but none of
them is a permission problem:

| # | What you run | What you see | Real cause | Fix | Log |
|---|---|---|---|---|---|
| 1 | The April repro unchanged: `nvidia/cuda:13.2.0-cudnn-devel-ubuntu22.04` (ncu 2026.1.0) | `Failed to initialize the profiler: LibraryNotLoaded. Check that a compatible driver library is loaded.` | That ncu version predates CC 10.7 | Use CUDA 13.5+ (ncu 2026.4+), for example `nvidia/cuda:13.5.1-cudnn-devel-ubuntu22.04` | `05_` |
| 2 | Repo Makefiles that call `sudo ncu` (master, `ncu-test` umma) | `make: sudo: No such file or directory`, Error 127 | No sudo on the nodes; it is not needed | Call `ncu` without sudo (this branch) | `06_` |
| 3 | A binary built for `sm_100a` (old umma Makefile) on an sm_107 GPU | `Done!` then `==WARNING== No kernels were profiled.`, exit 0 | An `sm_100a` cubin cannot run on sm_107, and the old code does not check the launch | Build `sm_107a` (this branch picks the GPU's own arch) | `07_` |
| 4 | Metric `dram__bytes_read.sum.per_second` on CC 10.7 | `(!) n/a` | The metric does not exist on this chip; the counter is `dram__bytes_op_read` | Use `dram__bytes_op_read.sum.per_second` on CC 10.7 (this branch's ldgsts Makefile does) | `08_` |

## Repro commands

Run from a login node. These are the same commands as in April; only the image tag changed. Add
`-A <account> -p <partition>` if your SLURM setup needs them. Drop `--pty` in a batch script.

```bash
git clone -b ncu-test-sm107 https://github.com/SemiAnalysisAI/microbench-blackwell.git saai-microbench-bwell
```

**1. ldgsts (DRAM and SM counters). Expected: a metrics table, no `==ERROR==`.**

```bash
srun --gres=gpu:1 --container-image=nvidia/cuda:13.5.1-cudnn-devel-ubuntu22.04 \
  --container-mounts=$PWD/saai-microbench-bwell/ldgsts_throughput/:/workspace/ \
  --container-workdir=/workspace/ --pty bash -c "make bench"
```

**2. The same, as your own non-root uid inside the container.** This is the case ERR_NVGPUCTRPERM is
about. Expected: the same metrics table.

```bash
srun --gres=gpu:1 --container-image=nvidia/cuda:13.5.1-cudnn-devel-ubuntu22.04 --no-container-remap-root \
  --container-mounts=$PWD/saai-microbench-bwell/ldgsts_throughput/:/workspace/ \
  --container-workdir=/workspace/ --pty bash -c "id -u; make bench"
```

**3. tcgen05 (UMMA) counters, which the UMMA microbenchmarks need. Expected: three `utcmma` metrics.**

```bash
srun --gres=gpu:1 --container-image=nvidia/cuda:13.5.1-cudnn-devel-ubuntu22.04 \
  --container-mounts=$PWD/saai-microbench-bwell/umma_throughput/:/workspace/ \
  --container-workdir=/workspace/ --pty bash -c "make prof"
```

**4. Check many nodes at once (one GPU per node). The last line per node is `RESULT: PASS` or `RESULT: FAIL <reason>`.**

```bash
srun -N <nodes> --ntasks-per-node=1 --gres=gpu:1 -l \
  --container-image=nvidia/cuda:13.5.1-cudnn-devel-ubuntu22.04 \
  --container-mounts=$PWD/saai-microbench-bwell:/repo bash /repo/ncu_check.sh
```

`ncu_check.sh` prints the GPU's compute capability and driver, the uid, `RmProfilingAdminOnly`, and the
ncu and nvcc versions. It then runs `make bench` in a private copy under `/tmp`, so the nodes do not
race on the shared checkout. It names the failure type: ERR_NVGPUCTRPERM, ncu too old, no kernel
launched, metric n/a, or no metrics.

**5. Known failure: the April image (ncu 2026.1) on CC 10.7.** Use the `ncu-test` branch unchanged.
Expected: `LibraryNotLoaded`, as in `05_`.

```bash
git clone -b ncu-test https://github.com/SemiAnalysisAI/microbench-blackwell.git saai-microbench-bwell-april
srun --gres=gpu:1 --container-image=nvidia/cuda:13.2.0-cudnn-devel-ubuntu22.04 \
  --container-mounts=$PWD/saai-microbench-bwell-april/ldgsts_throughput/:/workspace/ \
  --container-workdir=/workspace/ --pty bash -c "make bench"
```

Each node pulls about 5 GB from Docker Hub. On many nodes, import the image once to shared storage
and pass the `.sqsh` file to `--container-image` instead. That is how the logs here were made:

```bash
enroot import -o $HOME/nvidia+cuda+13.5.1-cudnn-devel-ubuntu22.04.sqsh docker://nvidia/cuda:13.5.1-cudnn-devel-ubuntu22.04
```

## If ERR_NVGPUCTRPERM appears

The message is:

```
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM
```

`ncu_repro_logs/09_REFERENCE_ERR_NVGPUCTRPERM_B200_April_2026_NOT_this_cluster.txt` shows a full run
with this error, from the B200 cluster in April. It means the node's driver restricts counters to admin users:

1. On the node: `grep RmProfilingAdminOnly /proc/driver/nvidia/params` prints `RmProfilingAdminOnly: 1`.
   The file shows the host driver's value from inside containers and pods too.
2. Fix on the host, not in a container: set the module option
   `options nvidia NVreg_RestrictProfilingToAdminUsers=0`, for example in
   `/etc/modprobe.d/nvidia-profiling.conf`. If the driver loads from the initramfs, regenerate it. Then
   reload the driver or reboot. For drivers managed by the GPU Operator, pass the same parameter through
   the operator's kernel-module parameter config. NVIDIA's guide is https://developer.nvidia.com/ERR_NVGPUCTRPERM.
3. Check again with `ncu_check.sh` (command 4).

## Changes from `ncu-test`

- `ldgsts_throughput/Makefile`:
  - Adds `-gencode arch=compute_107,code=sm_107`.
  - On CC 10.7 the DRAM metric is `dram__bytes_op_read.sum.per_second`; other GPUs keep `dram__bytes_read.sum.per_second`.
  - Still no sudo.
- `ldgsts_throughput/ldgsts_tput.cu`:
  - The SM count and L2 size come from the device, so the grid covers all SMs (the old grid was the B200's fixed 148).
  - Launch errors are checked.
- `umma_throughput/Makefile`:
  - Builds `sm_XXXa` for GPU 0's compute capability (`sm_107a` here; override with `make prof GPU_CC=100`) instead of a fixed `sm_100a`.
  - Calls `ncu` without `sudo`.
- `umma_throughput/umma_tput.cu`: checks the kernel launch, so a wrong-arch binary fails instead of printing `Done!`.
- `ncu_check.sh`: new per-node check (command 4).
- `ncu_repro_logs/`: logs of every case above.
  - Redacted: host names (`nodeNN`), user, uid, driver version, SM count and measured values (`<value>`, `<cycles>`).
  - The commands, errors, exit codes and tool versions are unchanged.
