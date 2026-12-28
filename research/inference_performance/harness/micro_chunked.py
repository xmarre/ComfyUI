#!/usr/bin/env python3
"""Separates two causes for the lower INT8 rate at large token counts.

Row chunks keep the weight tile and the activation rows of one launch smaller,
while the total work, power draw and duration stay the same. A higher rate with
chunks points to cache traffic or tile scheduling. An equal rate, together with
reduced clocks in the sustained phase, points to the power limit.
"""

import argparse
import json
import statistics
import subprocess
import threading

import torch

import comfy_kitchen
from micro_kernels import timed

FIELDS = "clocks.sm,clocks.mem,power.draw,utilization.gpu,temperature.gpu,clocks_event_reasons.active"


def sustained(call, seconds):
    """Runs one candidate continuously and samples the clocks and the power draw."""
    rows = []
    process = subprocess.Popen(["nvidia-smi", "--query-gpu=" + FIELDS, "--format=csv,noheader,nounits", "-lms", "100"],
                               stdout=subprocess.PIPE, text=True)
    reader = threading.Thread(target=lambda: rows.extend(line.strip().split(", ") for line in process.stdout), daemon=True)
    reader.start()
    first = torch.cuda.Event(enable_timing=True)
    first.record()
    count = 0
    while True:
        call()
        count += 1
        last = torch.cuda.Event(enable_timing=True)
        last.record()
        last.synchronize()
        elapsed = first.elapsed_time(last)
        if elapsed > seconds * 1000:
            break
    process.terminate()
    process.wait()
    reader.join()
    rows = rows[len(rows) // 3:]
    return {"mean_ms": elapsed / count, "sm_mhz": statistics.fmean(float(r[0]) for r in rows),
            "mem_mhz": statistics.fmean(float(r[1]) for r in rows), "power_w": statistics.fmean(float(r[2]) for r in rows),
            "temperature_c": max(float(r[4]) for r in rows), "event_reasons": sorted({r[5] for r in rows})}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    with torch.inference_mode():
        for in_features, out_features in ((6144, 6144), (6144, 16384), (16384, 6144)):
            weight = torch.randint(-127, 128, (out_features, in_features), device="cuda", dtype=torch.int8)
            scale = torch.full((out_features, 1), 0.01, device="cuda", dtype=torch.float32)
            for tokens in (4300, 16900, 65800):
                x = torch.randn(1, tokens, in_features, device="cuda", dtype=dtype)
                out = torch.empty(1, tokens, out_features, device="cuda", dtype=dtype)

                def whole():
                    return comfy_kitchen.int8_linear(x, weight, scale, out_dtype=dtype, convrot=True)

                def chunked(rows):
                    def call():
                        for start in range(0, tokens, rows):
                            out[:, start:start + rows] = comfy_kitchen.int8_linear(
                                x[:, start:start + rows], weight, scale, out_dtype=dtype, convrot=True)
                    return call

                candidates = {"whole": whole}
                candidates.update({"rows {}".format(rows): chunked(rows) for rows in (2048, 4096, 8192, 16384, 32768) if rows < tokens})
                samples, errors, peaks = timed(candidates, args.repeats)
                operations = 2 * tokens * in_features * out_features
                for name, call in candidates.items():
                    row = {"tokens": tokens, "in": in_features, "out": out_features, "dtype": args.dtype, "candidate": name}
                    if name in errors:
                        row["error"] = errors[name]
                    else:
                        median = statistics.median(samples[name])
                        row.update(median_ms=median, min_ms=min(samples[name]), max_ms=max(samples[name]),
                                   effective_tops=operations / median / 1e9, peak_extra_mib=peaks[name] / 2**20)
                        if name in ("whole", "rows 4096"):
                            row["sustained"] = sustained(call, args.seconds)
                            row["sustained"]["effective_tops"] = operations / row["sustained"]["mean_ms"] / 1e9
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
