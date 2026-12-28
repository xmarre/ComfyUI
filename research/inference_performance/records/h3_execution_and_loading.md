# MiniMax H3: execution under sparse attention, runtime adapters, loading, sampler and VAE

Classes as in [h3_lifecycle.md](h3_lifecycle.md): M measured in ordinary use, C cloud CPU measurement, S source,
D derived, H hypothesis. Same workflow. No change listed here has run on a GPU.

## Execution of one block (sparse attention, keep 2.5%)

Rows: about 42,000 low and 86,000 high in chunk 1, more in later chunks. Projections (in, out): qkv 5376 x 21504,
out 7168 x 5376, fc1 5376 x 28672, fc2 14336 x 5376. 50 blocks, 385.6 M multiply-accumulates for each row and block, 60% MLP.

| Mechanism | State in H3 | Remaining opportunity |
| --- | --- | --- |
| Prepared INT8 input shared by projections | each H3 projection has its own input | none; the Krea 2 design does not transfer |
| INT8 ConvRot kernel | existing fused rotation, quantization and GEMM, 365 to 437 TOPS, about 58% of peak (M) | kernel efficiency; no evidence yet that a layout reaches more |
| SwiGLU into fc2 | existing | none |
| RMSNorm and RoPE of q and k | existing, in place | none |
| Modulated RMSNorm, gated MLP residual | separate operations | ComfyUI fork PR 14, about 2% (D) |
| Per-token modulation rows | gathered into three `[rows, 5376]` tensors for each use | ComfyUI fork PR 14, about 2.5 s for each chunk with a mask (D) |
| fc1 output `[rows, 28672]` | materialized, halved above a row limit | streaming fc1 into fc2 saves at most 1.5% of a call (D) |
| Multi-block executor | none | dispatch is about 0.1% of a call and all intermediate traffic about 5% (D). Not justified. |
| Sparse attention itself | 34 to 52% of a call (D) | **largest part without a breakdown**: selection, gather and kernel are not separated in any trace |

## Runtime adapters against patched weights

| Option | VRAM | File reads on a LoRA change | Extra work | Verdict |
| --- | --- | --- | --- | --- |
| Patched weights, backup on the GPU | +15.8 GiB | none | none | current default |
| Patched weights, backup on file (PR 13) | 0 to 15.8 GiB, given up under pressure | 15.8 GiB after it was given up | none | good fallback |
| A: fixed base, runtime LoRA | adapter only | none | 0.024% multiply-accumulates for each rank | primary for low rank |
| B: LoRA inside the INT8 kernel | adapter only | none | the same | not needed: an in-place `addmm` after the fused kernel has no large temporary |
| C: prepared adapter | adapter only | none | the same | nothing to prepare beyond moving it once |
| D: choice by rank | | | | total rank up to about 64: runtime. 128 and above: patch, unless VRAM is short or LoRAs change for almost every run |
| E: file recovery for DoRA, partial and shape-changing adapters | only for these | only for these | none | in PR 17 and PR 13 |

- S: the LoRA loader of the workflow already has a runtime mode, off by default. It refuses DoRA.
- S: a runtime LoRA cost two tensors of the size of each layer's output and turned off the fused MLP kernel. PR 17 removes both.
- S: the core bypass loader dropped the first of two LoRAs and ignored DoRA magnitudes. Fixed in PR 17.
- S: the VDN adapter still patches `mlp.fc2`. With a runtime user LoRA the backup falls from 15.8 to 3.6 GiB, not to zero.
- D: a runtime LoRA equals the patched layer mathematically. Patching rounds the weight to INT8 again, so outputs differ.

## Loaders (source)

| Project | File access | Concurrency and unit | Staging and copy |
| --- | --- | --- | --- |
| llama.cpp `b66ba09` | mmap with populate, or reads, optional `O_DIRECT` | one reader, largest tensors first | 4 reused pinned buffers, asynchronous upload |
| ExLlamaV3 `a7c9ade` | `pread` | 8 threads x 4 slots x 4 MB, joins reads with gaps up to 512 KB | pinned slots, one stream for each thread, load-time arena |
| vLLM `32a5b8b` | mmap; page cache prefetch on network file systems | delegates to other loaders | through safetensors or the delegate |
| fastsafetensors `b23c6a6` | `O_DIRECT` | 16 threads, 16 MiB | two slots for each worker, optional GPUDirect Storage |
| Run:ai streamer `fde9ee9` | io_uring or `O_DIRECT` | 16 workers, queue depth 64 | pinned |
| safetensors 0.9 development `8265111` | page cache if it holds the chunk, else `O_DIRECT` | 16 threads | CUDA prefetch |
| stable-diffusion.cpp | reads or mmap | one thread for each physical core | per tensor |
| Basalt | `O_DIRECT`, batched io_uring, thread pool fallback | batches | staging |
| Strata | reads | up to 8 readers, 64 MB batches | page-locked |
| comfy-aimdo 0.6.2 | `pread`, optional cache drop | 8 threads, 2 MB | 64 MB pinned slots; only used with dynamic VRAM |

Transferred to ComfyUI's static path (PR 16): several readers, small reused staging buffers, one stream for each thread, a
bounded distance, page cache detection, `O_DIRECT` for files above a quarter of the RAM. The INT8 ConvRot weights are stored
as the kernel needs them, so no transformation is necessary. Not transferred: GPUDirect Storage, arenas.

C: 3 GiB of INT8 weights, cold: mapping 2.0 to 2.2, read-ahead 2.5 to 2.8, threaded `O_DIRECT` 3.0 to 3.5 GiB/s. Warm: mapping 2.0,
read-ahead 10.6 to 13.1, threaded reads 3.8 to 7.5 GiB/s, all without a GPU copy.

## Why loading is slow

- H3, 0.87 GiB/s: D, matches one synchronous 128 KiB read-ahead window for each 140 us. One thread faults, waits and copies. The
  read-ahead setting of the system was not read.
- Video VAE, 0.23 GiB/s, and text encoder, 45 to 78 s in some runs and 2.5 to 8 s in others: S, their weights were anonymous
  memory after the first load. M, few major faults and no guest swap. So the guest did not wait for its disk. H, the Windows
  host had paged out memory of the virtual machine. Hard faults of the virtual machine process during a load would decide this.
- Construction of tensors, header parsing and dtype conversion are small for these files (S). No trace separates the PCIe copy from the fault.

## Sampler time outside model calls (M: 33.4 s and 6 forecasts of 7.7 s in a 396 s sampler span)

| Part | Seconds | Cause |
| --- | --- | --- |
| Gaps between steps | 16.6 | D: the preview decodes 24 frames at output size on the sampler thread for each step. The gap scales with the pixel count. |
| Probe to high | 8.5 | M: 3.7 s text encoder unload, 0.9 s learned upscale, rest not separated |
| Stage ends, starts, low to probe | 8.4 | not separated |
| Forecasts | 7.7 | S: assembled in system RAM; Spectrum PR 138 computes them on the GPU |

First-touch page faults: 49 million for each prompt (M), up to 25 to 30 s of CPU time over all threads (D). PR 15 turns on huge
pages for large CPU tensors.

## Video VAE (M: 34.2 s decode, 91% GPU use)

48 tiles of 256 px with 64 px overlap, and 7 latent frames for 5 new ones: the decoder computes 2.6 times the output (S). The model
defines tile and window size, so more VRAM does not remove this: larger tiles change the output. More VRAM only keeps the decoder
resident. PR 15 copies finished frames while the next ones decode (up to 3 s, D). A distilled decoder is faster with a different
output. In a later chunk one of the overlapped 17-frame windows (about 1.5 s) is decoded again without need. That needs an interface
between decoder and continuation node and is not implemented.

## Continuation

| Selection | Attention in later chunks | Skipped steps in later chunks |
| --- | --- | --- |
| neither PR 112 nor 113 | sparse, by accident | no |
| PR 113, `continuation_forecasting` off (default) | sparse | no |
| PR 113, `low_and_probe` or `all_stages` | sparse | in the named stages |
| PR 112 alone | VDN window attention and learned linear branch | possible |

H: sparse attention in both chunks may help the join, because both chunks then use the same attention. No comparison isolates it.
Equal grids only show that no key correction is needed. They do not show that the two attention types are equivalent.

## NVFP4

C, one 1024 x 5376 layer, random operands, output signal to noise: INT8 ConvRot 38.1 dB, NVFP4 weights 20.4 dB, NVFP4 weights and
activations 17.4 dB. With uneven column scales 26.5, 12.5 and 9.6 dB. Conversion from INT8 instead of the original weights changes the
weight error by at most 0.1 dB, so an existing INT8 checkpoint is a sufficient source.
S: the NVFP4 layout has no fused activation, so the SwiGLU and residual fusion would be lost until a kernel exists. A patched low-rank
LoRA is smaller than an NVFP4 step in most places, so NVFP4 needs runtime LoRAs. MLP only: 11.6 to 6.5 GB of weights, 30 to 57 s for each
two-chunk generation (D, from isolated kernel speeds). Not implemented; the error is about 100 times that of INT8 in power.

## Pull requests

ComfyUI fork 13 (file-backed weights), 14 (block fusion), 15 (frame copy), 16 (threaded reads, on 13), 17 (runtime LoRA); Spectrum 137, 138;
continuation 112, 113. All are drafts with CPU tests only.
