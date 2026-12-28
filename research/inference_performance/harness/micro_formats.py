#!/usr/bin/env python3
"""Compares quantized linear formats at the main projection shapes of Krea 2 and MiniMax H3.

Each candidate includes the activation quantization that inference needs for
every call. The rows marked "product only" exclude it. Random operands give the
speed of a format and say nothing about its output quality.
"""

import argparse
import json
import statistics

import torch

import comfy_kitchen
from micro_kernels import timed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    shapes = [(tokens, *shape) for tokens in (4320, 16896, 65792)
              for shape in ((6144, 6144), (6144, 16384), (16384, 6144))]
    shapes += [(tokens, *shape) for tokens in (16896, 48000) for shape in ((5376, 14336), (14336, 5376))]
    with torch.inference_mode():
        for tokens, in_features, out_features in shapes:
            dtype = torch.bfloat16
            x = torch.randn(tokens, in_features, device="cuda", dtype=dtype)
            weight = torch.randn(out_features, in_features, device="cuda", dtype=dtype)
            weight_int8 = torch.randint(-127, 128, weight.shape, device="cuda", dtype=torch.int8)
            weight_scale = torch.full((out_features, 1), 0.01, device="cuda", dtype=torch.float32)
            scale_x = (x.abs().amax().float() / (6.0 * 448.0)).reshape(())
            scale_w = (weight.abs().amax().float() / (6.0 * 448.0)).reshape(())
            weight_fp4, blocks_fp4 = comfy_kitchen.quantize_nvfp4(weight, scale_w)
            weight_fp8, blocks_fp8 = comfy_kitchen.quantize_mxfp8(weight)
            x_fp4 = comfy_kitchen.quantize_nvfp4(x, scale_x)
            x_fp8 = comfy_kitchen.quantize_mxfp8(x)

            def nvfp4(quantized=None):
                data, blocks = quantized or comfy_kitchen.quantize_nvfp4(x, scale_x)
                return comfy_kitchen.scaled_mm_nvfp4(data, weight_fp4, scale_x, scale_w, blocks, blocks_fp4, out_dtype=dtype)

            def mxfp8(quantized=None):
                data, blocks = quantized or comfy_kitchen.quantize_mxfp8(x)
                return comfy_kitchen.scaled_mm_mxfp8(data, weight_fp8, blocks, blocks_fp8, out_dtype=dtype)

            candidates = {
                "int8 convrot": lambda: comfy_kitchen.int8_linear(x, weight_int8, weight_scale, out_dtype=dtype, convrot=True),
                "nvfp4": nvfp4,
                "nvfp4 product only": lambda: nvfp4(x_fp4),
                "mxfp8": mxfp8,
                "mxfp8 product only": lambda: mxfp8(x_fp8),
            }
            samples, errors, peaks = timed(candidates, args.repeats)
            operations = 2 * tokens * in_features * out_features
            for name in candidates:
                row = {"tokens": tokens, "in": in_features, "out": out_features, "candidate": name}
                if name in errors:
                    row["error"] = errors[name]
                else:
                    median = statistics.median(samples[name])
                    row.update(median_ms=median, min_ms=min(samples[name]), max_ms=max(samples[name]),
                               effective_tops=operations / median / 1e9, peak_extra_mib=peaks[name] / 2**20)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
