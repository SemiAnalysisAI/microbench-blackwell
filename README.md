# GPU Microbenchmarks

A collection of microbenchmarks for data center GPUs, one directory per
architecture.

| Path | Architecture | Hardware |
|---|---|---|
| `blackwell/` | NVIDIA Blackwell (SM 100) | B200 |
| `cdna4/` | AMD CDNA 4 (gfx950) | Instinct MI355X |

## Blackwell

Memory throughput, latency, tensor core (UMMA) performance, and HBM-resident
elementwise throughput.

https://newsletter.semianalysis.com/p/dissecting-nvidia-blackwell-tensor

<img width="1456" height="1231" alt="image" src="https://github.com/user-attachments/assets/104eabab-7c77-403f-b669-3402cc7a4b86" />

| Path | Purpose |
|---|---|
| `blackwell/ldgsts_throughput/` | LDGSTS HBM throughput |
| `blackwell/tma2d_throughput/` | TMA 2D HBM throughput |
| `blackwell/ldgsts_latency/` | LDGSTS latency |
| `blackwell/tma2d_latency/` | TMA 2D latency |
| `blackwell/umma_throughput/` | UMMA tensor-core throughput |
| `blackwell/umma_latency/` | UMMA tensor-core latency |
| `blackwell/elementwise_throughput/` | fp32 HBM-resident activation/elementwise throughput |

## CDNA 4

Work in progress. See `cdna4/`.

## Acknowledgements

Compute for this project is generously sponsored by **Nebius** and **Verda**.

<p align="center">
  <img src="assets/nebius_logo.jpeg" alt="Nebius" height="100">
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/verda_cl_logo.jpeg" alt="Verda" height="100">
</p>
