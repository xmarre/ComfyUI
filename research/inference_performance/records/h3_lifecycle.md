# MiniMax H3 lifecycle, loading, residency and attention

Classes: M measured on the reference system in ordinary use (existing traces, no new GPU run), C cloud CPU measurement,
S source, D derived, H hypothesis. Workflow: two chunks, 1504x1120 output, low stage 1056x768, INT8 ConvRot weights, core
sparse attention (Spark, keep 2.5%), VDN adapters, Spectrum, progressive continuation, `--highvram`, static VRAM.

## Findings

| Id | Class | Finding |
| --- | --- | --- |
| L1 | M | 95 generations in 14 days: median 460 s, 90th percentile 584 s. Model moves take 5.0% and text encoder moves 3.7% of all time. Median residency time is 10.3 s, 90th percentile 77.4 s. |
| L2 | M | A warm run of 463.5 s: sampler 390.3, VAE 35.3, text encoder 16.7, other nodes 10.6, residency 10.1 s. Model calls take about 355 s of the sampler. |
| L3 | M | A LoRA adds 16,181 MiB of VRAM (41,404 against 25,223 MiB). |
| L4 | S | Cause of L3: with `--highvram` the offload device is the GPU. Weight backups stay in VRAM, and unloading frees nothing. |
| L5 | M | The first prompt after a LoRA change has a 58 to 72 s idle gap before the first step, against 9 to 18 s without a LoRA. |
| L6 | S, C | Cause of L5: the Spectrum weight profile dequantized every patched INT8 weight to sample a few values. Synthetic CPU test: 77 s and 262 GiB of page faults, against 1.5 s with sampled rotation groups. The trace shows a matching fault volume. |
| L7 | S, M | The Spark producer replaces VDN attention in both chunks. The console log shows the producer for each stage of both chunks and no VDN attention check. |
| L8 | S | The continuation node must remove that producer. Its check uses the dotted module name, and ComfyUI loads `comfy_extras` nodes under a path-derived name. The check never matches. |
| L9 | M, S | Chunk 1 skips 6 of 17 model calls, chunk 2 skips none. Cause: L8 also suppresses the attention receipts that Spectrum needs. The live module name was not read out. |
| L10 | M | Call times: chunk 1 low 8.17, high 15.82 s; chunk 2 low 10.07, high 20.52 s. About 160 to 185 us for each row, nearly linear in the row count. |
| L11 | D | INT8 projections take about 48 to 66% of a call with Spark attention. The 75 to 80% attention share holds only for dense attention. |
| L12 | D | Reference images are 4 to 9% of the rows. Reference pruning or caching (upstream PR 18714 reports 1.8 to 2.06x for reference-heavy inputs) has little effect here. |
| L13 | M | A first H3 load moves 19.5 GiB in 22.5 s (0.87 GiB/s). The video VAE loads at 0.23 GiB/s. |
| L14 | C | Read-ahead with `MADV_POPULATE_READ`: cold mapping 1.5 to 2.2 GiB/s without, 2.6 to 2.8 GiB/s with it. Warm 4.7 to 5.3 against 5.7 to 7.7 GiB/s. |
| L15 | S | With dynamic VRAM, aimdo reads file slices with `pread` into a pinned buffer and copies them to the device. The static path copies from pageable mapped memory. |
| L16 | S | Basalt reads weights with `O_DIRECT` and batched io_uring requests, with a thread pool as fallback (`src/platform/direct_file_posix.cpp`). |
| L17 | D | Schedule simulation with the real Spectrum runtime: a stage whose attention statistics start cold keeps 6 of 10 and 4 of 6 calls. |

## Decisions

| Decision | Reason |
| --- | --- |
| Keep unmodified weights on their file mapping (ComfyUI fork PR 13) | L3, L4 |
| Sample INT8 weights by rotation group (Spectrum PR 137) | L5, L6 |
| Recognize the sparse node by source file (continuation PR 112) | L8 |
| Keep the producer in equal-grid stages and publish its route (continuation PR 113) | L9, L17. No partition mask is needed on one grid. |
| Keep the 10 GiB VDN admission reserve | It removed a measured high-stage slowdown. Its evictions should end when L3 is fixed. |
| No GPUDirect Storage. Threaded reads with page cache detection instead (ComfyUI fork PR 16) | GPUDirect Storage support under WSL2 is not documented. See [h3_execution_and_loading.md](h3_execution_and_loading.md). |
| No new conditioning cache | The execution cache already reuses node outputs when the inputs are unchanged. |

## Rejected or open

- Rejected: reference-token pruning and caching for this workflow (L12).
- Open: quality effect of Spark in place of VDN attention. The adapters are active, their learned linear branch is not.
- Sampler time outside model calls, VAE decode, runtime LoRA, loaders and NVFP4: [h3_execution_and_loading.md](h3_execution_and_loading.md).
- No change listed here has run on a GPU.
