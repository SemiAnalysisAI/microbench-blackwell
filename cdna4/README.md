# CDNA 4 Microbenchmarks

Microbenchmarks for AMD CDNA 4 (compiler target `gfx950`), run on the Instinct
MI355X. Work in progress.

Each benchmark gets its own directory, laid out like the ones under
`../blackwell/`: one HIP kernel, a script that sweeps its parameters, and the
results as CSV.

| Benchmark | What it measures |
|---|---|
| `tools/cu_query.hip` | Which Compute Units a kernel can land on, per die |
