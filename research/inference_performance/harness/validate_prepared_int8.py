"""Time and check one Krea 2 block with prepared INT8 inputs.

usage: validate_prepared_int8.py --comfyui DIR [--kitchen DIR] [--output FILE] [--dry-run]

Runs one transformer block with random INT8 ConvRot weights at the real Krea 2 widths. No
checkpoint is read. DIR of --comfyui must contain the COMFY_KREA2_FUSED_INT8 route, and DIR of
--kitchen an unpacked comfy-kitchen build with prepared INT8 inputs.

Arms:
  separate   existing block code
  shared     existing block code with shared and gated INT8 quantization
  existing   prepared inputs, made with rms_adaln and the plain ConvRot quantizer
  prepared   prepared inputs, made with the fused producer kernel

--dry-run uses the CPU and small shapes to check the script.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time

WARMUP, REPEATS = 3, 20
MIN_FREE_GIB, MAX_UTILIZATION = 8, 10


def gpu_state():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,utilization.gpu,clocks.sm,power.draw",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=10)
    free, utilization, clock, power = out.stdout.splitlines()[0].split(",")
    return {"free_gib": float(free) / 1024, "utilization": float(utilization), "clock": float(clock), "power": float(power)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--comfyui", required=True)
    parser.add_argument("--kitchen")
    parser.add_argument("--output")
    parser.add_argument("--tokens", type=int, default=4300)
    parser.add_argument("--deadline", type=float, default=120, help="seconds for the whole process")
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()

    # The process ends at the deadline in any state. The driver then releases the GPU memory.
    def expire():
        print("deadline reached, no result", flush=True)
        os._exit(3)

    watchdog = threading.Timer(options.deadline, expire)
    watchdog.daemon = True
    watchdog.start()

    result = {"dry_run": options.dry_run, "tokens": 64 if options.dry_run else options.tokens, "warmup": WARMUP, "repeats": REPEATS}
    if not options.dry_run:
        result["before"] = gpu_state()
        if result["before"]["free_gib"] < MIN_FREE_GIB or result["before"]["utilization"] > MAX_UTILIZATION:
            sys.exit(f"the GPU is in use, nothing was run: {result['before']}")

    sys.path[:0] = [d for d in (options.kitchen, options.comfyui) if d]
    import torch
    from comfy.cli_args import args

    # model_management selects the device when it is imported.
    args.cpu = options.dry_run
    from comfy import ops
    from comfy.ldm.krea2 import model
    from comfy.quant_ops import QuantizedTensor, ck, get_layout_class
    from comfy.utils import convert_old_quants

    layout = get_layout_class("TensorWiseINT8Layout")
    fused_producer = getattr(layout, "prepare_rms_adaln_input", None)
    if fused_producer is None or not hasattr(model, "_FUSED_INT8"):
        sys.exit("the ComfyUI or comfy-kitchen directory has no prepared INT8 inputs")

    device = torch.device("cpu" if options.dry_run else "cuda")
    dtype, features, tokens = torch.bfloat16, 1024 if options.dry_run else 6144, result["tokens"]
    split_producer_calls, fused_producer_calls = [], []

    def split_producer(x, scale, shift, eps, split):
        assert split is None
        out = layout.prepare_input(ck.rms_adaln(x, scale, shift, eps))
        split_producer_calls.append(out is not NotImplemented)
        return out

    def counted_producer(*a):
        out = fused_producer(*a)
        fused_producer_calls.append(out is not NotImplemented)
        return out

    arms = {"separate": (False, "", False, counted_producer), "shared": (True, "1", False, counted_producer),
            "existing": (False, "", True, split_producer), "prepared": (False, "", True, counted_producer)}

    with torch.inference_mode():
        torch.manual_seed(0)
        block = model.SingleStreamBlock(features, features // 128, 4, kvheads=features // 512, device=device,
                                        operations=ops.mixed_precision_ops({}, compute_dtype=dtype))
        names = [n for n, m in block.named_modules() if hasattr(m, "in_features")]
        state, layers = {}, {}
        for name, value in block.named_parameters():
            if name.endswith("scale") or name == "mod.lin":
                state[name] = torch.randn(value.shape, dtype=dtype, device=device) * 0.2
        for name in names:
            linear = block.get_submodule(name)
            value = torch.randn(linear.out_features, linear.in_features, device=device) / linear.in_features ** 0.5
            weight = QuantizedTensor.from_float(value.to(dtype), "TensorWiseINT8Layout", per_channel=True,
                                                convrot=True, convrot_groupsize=256)
            state[name + ".weight"], state[name + ".weight_scale"] = weight._qdata, weight._params.scale
            layers[name] = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
            del value, weight
        state, _ = convert_old_quants(state, metadata={"_quantization_metadata": json.dumps({"layers": layers})})
        block.load_state_dict(state, strict=False, assign=True)
        block.to(device)
        x = torch.randn(1, tokens, features, dtype=dtype, device=device)
        vec = torch.randn(1, 1, 6 * features, dtype=dtype, device=device) * 0.3
        ids = torch.arange(tokens, device=device, dtype=torch.float32)[None, :, None].expand(1, -1, 3)
        freqs = model.EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])(ids)

        def run(arm, *inputs):
            model._SHARE_INT8, model._GATED_INT8, model._FUSED_INT8, layout.prepare_rms_adaln_input = arms[arm]
            return block(*inputs)

        if not options.dry_run:
            ops.LinearInput.warm(x.device, dtype)
            torch.cuda.synchronize()
        outputs, peaks = {}, {}
        for arm in arms:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            outputs[arm] = run(arm, x, vec, freqs)
            if device.type == "cuda":
                peaks[arm] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
        if not all(fused_producer_calls) or not all(split_producer_calls) or len(split_producer_calls) != 2:
            sys.exit("a prepared route declined, so its time would be the time of the fallback")

        times = {arm: [] for arm in arms}
        order = list(arms)
        for i in range(WARMUP + REPEATS):
            for arm in order[i % 4:] + order[:i % 4]:
                if device.type == "cuda":
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    run(arm, x, vec, freqs)
                    end.record()
                    end.synchronize()
                    elapsed = start.elapsed_time(end)
                else:
                    begin = time.perf_counter()
                    run(arm, x, vec, freqs)
                    elapsed = (time.perf_counter() - begin) * 1e3
                if i >= WARMUP:
                    times[arm].append(elapsed)

        # The same INT8 weights in fp32 give the result without activation quantization.
        for name in names:
            linear = block.get_submodule(name)
            linear.weight = torch.nn.Parameter(linear.weight.to(torch.float32), requires_grad=False)
        reference = run("separate", x.float(), vec.float(), freqs)
        change = (reference - x).norm()
        errors = {arm: ((out.float() - reference).norm() / change).item() for arm, out in outputs.items()}

    layout.prepare_rms_adaln_input = fused_producer
    result["arms"] = {arm: {"median_ms": statistics.median(times[arm]),
                            "quartiles_ms": statistics.quantiles(times[arm], n=4)[::2],
                            "peak_mib": peaks.get(arm), "relative_error": errors[arm]} for arm in arms}
    if not options.dry_run:
        result["after"] = gpu_state()
        result["torch"], result["gpu"] = torch.__version__, torch.cuda.get_device_name()
    text = json.dumps(result, indent=1)
    print(text)
    if options.output:
        with open(options.output, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
