#!/usr/bin/env python3
"""Writes an NVFP4 copy of a floating-point diffusion checkpoint for quality experiments.

Linear weights that match --layers become NVFP4. Weights that match --int8-layers
are copied from an INT8 checkpoint of the same model instead. All other tensors
are copied unchanged. The conversion uses one tensor scale and block scales
without calibration, so its quality is a lower bound for NVFP4.
"""

import argparse
import json
import re

import torch
from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout
from safetensors import safe_open
from safetensors.torch import save_file

KREA2 = r"(^|\.)blocks\.\d+\.(attn\.(wq|wk|wv|gate|wo)|mlp\.(gate|up|down))\.weight$"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--layers", default=KREA2)
    parser.add_argument("--int8-source")
    parser.add_argument("--int8-layers", default=r"(?!)")
    args = parser.parse_args()
    selected, int8 = re.compile(args.layers), re.compile(args.int8_layers)
    if args.int8_layers != r"(?!)" and not args.int8_source:
        parser.error("--int8-layers needs --int8-source")
    tensors, counts = {}, {"nvfp4": 0, "int8": 0, "copied": 0}
    donor = safe_open(args.int8_source, "pt") if args.int8_source else None
    donor_keys = set(donor.keys()) if donor else set()
    with safe_open(args.source, "pt") as source:
        metadata = source.metadata()
        for key in source.keys():
            name = key.removesuffix(".weight")
            if int8.search(key):
                parts = [k for k in donor_keys if k == key or k in (name + ".weight_scale", name + ".comfy_quant")]
                if len(parts) != 3:
                    raise ValueError("INT8 source lacks " + key)
                tensors.update({k: donor.get_tensor(k) for k in parts})
                counts["int8"] += 1
            elif selected.search(key):
                weight = source.get_tensor(key)
                if weight.ndim != 2 or not weight.is_floating_point():
                    raise ValueError("not a floating-point matrix: " + key)
                data, params = TensorCoreNVFP4Layout.quantize(weight.to("cuda", torch.float32))
                for suffix, value in TensorCoreNVFP4Layout.state_dict_tensors(data, params).items():
                    tensors[key + suffix] = value.cpu().contiguous()
                tensors[name + ".comfy_quant"] = torch.tensor(list(json.dumps({"format": "nvfp4"}).encode()), dtype=torch.uint8)
                counts["nvfp4"] += 1
            else:
                tensors[key] = source.get_tensor(key)
                counts["copied"] += 1
    save_file(tensors, args.output, metadata)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
