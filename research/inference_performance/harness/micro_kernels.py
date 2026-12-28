#!/usr/bin/env python3
"""Times attention and linear kernels at Krea 2 and MiniMax H3 tensor shapes.

Isolated kernel times do not establish end-to-end gains. They show which
operators run far below the hardware rate and which dispatch choices differ.
Each row states the operation count, so effective rates can be compared with
the peak rate of the numeric format.
"""

import argparse
import json
import random
import statistics

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import comfy_kitchen

HEAD_DIM = 128


def timed(candidates, repeats, seed=0):
    """Times the candidates in a new random order for each repeat. The first repeat is discarded."""
    order = random.Random(seed)
    samples = {name: [] for name in candidates}
    errors, peaks = {}, {}
    names = list(candidates)
    for iteration in range(repeats + 1):
        order.shuffle(names)
        for name in [n for n in names if n not in errors]:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            try:
                begin.record()
                candidates[name]()
                end.record()
                end.synchronize()
            except (RuntimeError, ValueError, TypeError) as error:
                errors[name] = str(error).splitlines()[0][:200]
                torch.cuda.empty_cache()
                continue
            peaks[name] = torch.cuda.max_memory_allocated() - base
            if iteration:
                samples[name].append(begin.elapsed_time(end))
    return samples, errors, peaks


def emit(kind, shape, ops, samples, errors, peaks):
    for name, values in samples.items():
        row = {"kind": kind, "shape": shape, "candidate": name}
        if name in errors:
            row["error"] = errors[name]
        else:
            median = statistics.median(values)
            row.update(median_ms=median, min_ms=min(values), max_ms=max(values), n=len(values),
                       effective_tops=ops / median / 1e9, peak_extra_mib=peaks[name] / 2**20)
        print(json.dumps(row), flush=True)


def relative_error(value, reference):
    return ((value.double() - reference.double()).norm() / reference.double().norm()).item()


def attention(tokens, heads, kv_heads, dtype, repeats):
    q = torch.randn(1, heads, tokens, HEAD_DIM, device="cuda", dtype=dtype)
    k = torch.randn(1, kv_heads, tokens, HEAD_DIM, device="cuda", dtype=dtype)
    v = torch.randn(1, kv_heads, tokens, HEAD_DIM, device="cuda", dtype=dtype)
    factor = heads // kv_heads

    def expand():
        if factor == 1:
            return k, v
        return k.repeat_interleave(factor, dim=1), v.repeat_interleave(factor, dim=1)

    def sdpa(backend, grouped):
        def call():
            key, value = (k, v) if grouped else expand()
            with sdpa_kernel(backend):
                return F.scaled_dot_product_attention(q, key, value, enable_gqa=grouped)
        return call

    def kitchen(grouped):
        def call():
            key, value = (k, v) if grouped else expand()
            return comfy_kitchen.int8_attention(q, key, value)
        return call

    candidates = {}
    for grouped in ([False, True] if factor > 1 else [False]):
        suffix = " grouped" if grouped else " expanded" if factor > 1 else ""
        candidates["flash" + suffix] = sdpa(SDPBackend.FLASH_ATTENTION, grouped)
        candidates["cudnn" + suffix] = sdpa(SDPBackend.CUDNN_ATTENTION, grouped)
        candidates["efficient" + suffix] = sdpa(SDPBackend.EFFICIENT_ATTENTION, grouped)
        candidates["kitchen_int8" + suffix] = kitchen(grouped)
    shape = {"tokens": tokens, "heads": heads, "kv_heads": kv_heads, "dtype": str(dtype)}
    # Two tokens x tokens x width products, two operations for each multiply-add.
    emit("attention", shape, 4 * tokens * tokens * heads * HEAD_DIM, *timed(candidates, repeats))
    if factor > 1:
        for name in ("flash", "cudnn", "kitchen_int8"):
            try:
                expanded, grouped = candidates[name + " expanded"](), candidates[name + " grouped"]()
            except (RuntimeError, ValueError, TypeError):
                continue
            print(json.dumps({"kind": "grouped_vs_expanded", "shape": shape, "candidate": name,
                              "equal": torch.equal(expanded, grouped),
                              "relative_l2": relative_error(grouped, expanded)}), flush=True)


def linear(tokens, in_features, out_features, dtype, repeats):
    x = torch.randn(1, tokens, in_features, device="cuda", dtype=dtype)
    dense = torch.randn(out_features, in_features, device="cuda", dtype=dtype)
    weight = torch.randint(-127, 128, (out_features, in_features), device="cuda", dtype=torch.int8)
    scale = torch.full((out_features, 1), 0.01, device="cuda", dtype=torch.float32)
    candidates = {
        "dense": lambda: F.linear(x, dense),
        "int8": lambda: comfy_kitchen.int8_linear(x, weight, scale, out_dtype=dtype),
        "int8 convrot": lambda: comfy_kitchen.int8_linear(x, weight, scale, out_dtype=dtype, convrot=True),
    }
    shape = {"tokens": tokens, "in": in_features, "out": out_features, "dtype": str(dtype)}
    emit("linear", shape, 2 * tokens * in_features * out_features, *timed(candidates, repeats))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--only", choices=("attention", "linear"))
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    properties = torch.cuda.get_device_properties(0)
    print(json.dumps({"kind": "metadata", "device": properties.name, "sm": properties.multi_processor_count,
                      "capability": [properties.major, properties.minor], "torch": torch.__version__,
                      "cudnn": torch.backends.cudnn.version()}), flush=True)
    with torch.inference_mode():
        if args.only != "linear":
            for tokens in (4300, 16900, 65800):
                attention(tokens, 48, 12, dtype, args.repeats)
                torch.cuda.empty_cache()
            for tokens in (16880, 48000, 97000):
                attention(tokens, 56, 56, dtype, args.repeats)
                torch.cuda.empty_cache()
        if args.only != "attention":
            for tokens in (4300, 16900, 65800):
                for shape in ((6144, 6144), (6144, 16384), (16384, 6144)):
                    linear(tokens, *shape, dtype, args.repeats)
                    torch.cuda.empty_cache()
            for tokens in (16880, 48000):
                for shape in ((5376, 7168), (7168, 5376), (14336, 5376), (5376, 14336)):
                    linear(tokens, *shape, dtype, args.repeats)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
