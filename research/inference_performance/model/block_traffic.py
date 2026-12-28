"""Memory traffic, live intermediates and attention rates of Krea 2 and MiniMax H3 blocks.

usage: block_traffic.py [--bandwidth GB/s]

Traffic counts tensor bytes that an operation reads plus writes outside the matrix
products and the attention kernel. Operand reads and result writes of an INT8 product
belong to the product. A residual that its epilogue reads is counted here. Caches,
modulation rows and packing inside attention are not counted. The times are bytes
divided by peak bandwidth, which is a lower bound for these bytes and not a prediction.
"""
import argparse

FP16 = 2


def quantize(width, projections=1):
    """Read 16-bit rows and write INT8 rows, once for each projection."""
    return 1.5 * width * projections


def krea2_routes():
    """Bytes for each block in units of one activation, tokens * 6144 * 2."""
    q, kv, ffn = 1.0, 0.25, 16384 / 6144
    qk = q + kv
    norm = 1 + 2 + 2 + 2 + 2 + 1             # cast to fp32, rms_norm, cast back
    qk_norm = qk * norm
    rope = 2 * qk
    expand = 2 * (kv + q)                    # K and V from 12 to 48 heads
    merge = 2                                # attention output to [B, L, D]
    separate = {
        "norm": 2 * norm, "modulation": 2 * 4, "input quantization": quantize(1, 6),
        "QK norm and RoPE": qk_norm + rope, "K/V expansion": expand, "head merge": merge,
        "gate activation": 5 + 5 * ffn, "gated quantization": quantize(1 + ffn), "residual": 2 * 5,
    }
    # rms_adaln, rms_rope and addcmul_ of released comfy-kitchen and PyTorch.
    fp_fused = separate | {"norm": 2 * 2, "modulation": 0, "QK norm and RoPE": rope, "residual": 2 * 3}
    shared = fp_fused | {"input quantization": quantize(1, 2), "gate activation": 0,
                         "gated quantization": 2.5 * (1 + ffn)}
    prepared = shared | {"norm": 0, "residual": 2 * 1}
    native = prepared | {"QK norm and RoPE": 0, "K/V expansion": 0, "head merge": 0,
                         "gated quantization": 2.5 + quantize(ffn)}
    return {"separate operations": separate, "fused fp kernels": fp_fused,
            "fused fp + shared and gated INT8": shared, "prepared INT8 inputs": prepared,
            "all producers and consumers fused": native}


def h3_routes():
    """Bytes for each block in units of tokens * 5376 * 2, above the MLP chunk limit."""
    inner, ffn = 7168 / 5376, 14336 / 5376
    current = {
        "norm": 2 * 2, "modulation": 2 * 4, "input quantization": quantize(1, 2),
        "QK norm and RoPE": 2 * 2 * inner, "head merge": 2 * inner, "attention output quantization": quantize(inner),
        "gated quantization": 2.5 * ffn, "chunk copy": 2, "residual": 2 * 3,
    }
    return {"current": current,
            "prepared INT8 inputs": current | {"norm": 0, "modulation": 0, "chunk copy": 0, "residual": 2 * 1}}


def krea2_live():
    """Largest set of live block tensors at the SwiGLU product, in activation units."""
    ffn = 16384 / 6144
    return {
        "separate operations": 2 + 4 * ffn,         # x, input, gate, up, silu(gate), product
        "prepared INT8 inputs": 1 + 2.5 * ffn,      # x, gate, up, INT8 rows of the product
    }


def attention_rate(tokens, heads, head_dim, milliseconds):
    """T operations per second of the two products of dense attention."""
    return 2 * 2 * tokens ** 2 * heads * head_dim / (milliseconds * 1e-3) / 1e12


def report(name, routes, tokens, width, blocks, bandwidth):
    unit = tokens * width * FP16 / 1e9
    print(f"\n{name}: {tokens} tokens, {blocks} blocks, unit {unit * 1e3:.1f} MB")
    print(f"{'route':<36}{'units':>8}{'GB/block':>10}{'GB/call':>9}{'ms/call at peak bandwidth':>27}")
    for route, parts in routes.items():
        units = sum(parts.values())
        total = units * unit * blocks
        print(f"{route:<36}{units:>8.1f}{units * unit:>10.2f}{total:>9.1f}{total / bandwidth * 1e3:>27.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bandwidth", type=float, default=1792, help="GB/s")
    bandwidth = parser.parse_args().bandwidth
    for tokens in (4300, 16900):
        report("Krea 2", krea2_routes(), tokens, 6144, 28, bandwidth)
        for route, units in krea2_live().items():
            print(f"  live at the SwiGLU product, {route}: {units * tokens * 6144 * FP16 / 1e6:.0f} MB")
    for tokens in (39000, 55000):
        report("MiniMax H3", h3_routes(), tokens, 5376, 50, bandwidth)

    # Measured attention times for each block, findings M2.
    print("\nH3 attention at 97,000 tokens (56 heads of 128)")
    for name, ms, peak in (("Flash, fp16", 1204, 503.8), ("INT8", 665, 1007.6)):
        rate = attention_rate(97000, 56, 128, ms)
        print(f"  {name}: {rate:.0f} T/s, {rate / peak:.0%} of the peak rate at boost clock")


if __name__ == "__main__":
    main()
