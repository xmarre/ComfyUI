# Experiments

Patches apply to ComfyUI `f0c5e28f`. They are prototypes, not integration candidates, until the listed GPU evidence exists.

## `krea2_grouped_attention.patch`

- **Hypothesis:** passing 12 K/V heads to attention, instead of 48 repeated heads, reduces time and peak memory with
  the same result. A dense backend that a node selects can keep this path and the CUDA graphs.
- **Competing explanation:** the kernels gain nothing because the attention product dominates, or grouped inputs
  select a slower kernel.
- **Rejects the hypothesis:** no reduction in model call time beyond the spread of repeats, or a latent difference above
  the difference between two runs of the reference.
- **Fallback:** K/V stay expanded for custom overrides, seamless tiling and the sparse kernels that a checkpoint selects.
- **Open contract:** a graph captured with one dense backend is invalid for another. A wrapper that changes the
  backend between steps of one run needs graph invalidation.
- **Tests:** `tests-unit/comfy_test/test_krea2_grouped_attention.py` (8 pass on CPU). No GPU result yet.
