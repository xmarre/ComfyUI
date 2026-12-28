# Inference benchmark harness

The harness measures complete ComfyUI prompts, the sampler and single diffusion
model calls. It starts a separate server for each arm and does not change the
code path that it measures: the probe adds no transformer patches and no
attention override.

| File | Purpose |
|---|---|
| `run.py` | Starts servers, submits prompts, polls device memory, writes raw results |
| `workloads.py` | Krea 2 and MiniMax H3 prompts in API format |
| `perf_probe/` | Custom node with CUDA events, torch memory peaks, latents and an optional one-call profile |
| `micro_kernels.py` | Attention and linear kernels at Krea 2 and MiniMax H3 shapes |
| `micro_chunked.py`, `micro_formats.py` | Row chunks with clock and power sampling; INT8, NVFP4 and MXFP8 kernels |
| `quantize_checkpoint.py` | Writes an uncalibrated NVFP4 checkpoint for quality experiments |
| `compare_images.py` | PSNR against a reference arm and a contact sheet |
| `summarize.py` | Tables and latent comparison between arms |
| `plans/` | Workload and arm definitions |

## Usage

```
python run.py plans/krea2.json results/krea2 --workload krea2_1mp
python summarize.py results/krea2 --reference upstream
python micro_kernels.py > results/kernels.jsonl
```

The runner links `perf_probe` into `custom_nodes` of each ComfyUI root in the
plan and disables all other custom nodes. Use a separate ComfyUI checkout, not
an installation in use.

## Plan fields

- `root`, `python`, `model_paths`, `port`, `flags`, `env`, `unset_env`: defaults for all arms.
- `arms`: each arm can set `root`, `env` and `workload_overrides`, and can append `flags`.
- `workloads`: parameters for `workloads.py`, plus `warm_runs`, `profile_call` and `arms`.
- `rounds`: every second round reverses the arm order.
- `max_idle_memory_mib`, `max_idle_utilization`: limits above which the runner does not start.

## Reading the results

- `prompt_wall_s` is the time from submission to the end of the prompt, with the file saved.
- The first prompt of a server is `cold`: it includes model loading and text encoding. Warm prompts
  change only the seed, so ComfyUI reuses the loaded models and the conditioning.
- Node times follow server events. GPU work can continue after a node returns, so the sum is valid but
  the split between nodes is approximate.
- `device_s` of a model call is the interval between two CUDA events. Calls must not be added to
  `host_s`, because both cover the same work.
- `device.memory_mib` includes the desktop and all other processes. Torch peaks do not include
  allocations that the dynamic VRAM manager makes outside the torch allocator.
- The `profiled` prompt is excluded from the timing summary.
- A latent difference states numerical distance only. It does not establish visual quality.
- Host clocks can run slow in a virtual machine. `sample_device_s` covers the sampler with CUDA events. If it
  differs from `sample_wall_s` by more than about 1%, correct the wall times or do not compare them.
