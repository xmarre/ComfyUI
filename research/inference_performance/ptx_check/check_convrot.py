"""Compare the compiled ConvRot quantizer kernels with a float64 reference.

usage: check_convrot.py KERNELS.ptx [rows]
"""
import struct
import sys

import numpy as np
from ptx_block import _bf16, _f16, _to_bf16, _to_f16, Block

EPS = 1e-5


def hadamard(x):
    # The rotation uses the regular Hadamard matrix of order 4 and its Kronecker powers.
    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]) / 2
    h = np.kron(np.kron(h4, h4), np.kron(h4, h4))
    return (x.reshape(-1, 256) @ h).reshape(x.shape)


def main():
    ptx = open(sys.argv[1]).read()
    rows_checked = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    rng = np.random.default_rng(0)
    for bfloat in (True, False):
        to16, from16 = (_to_bf16, _bf16) if bfloat else (_to_f16, _f16)
        quant = lambda v: from16(to16(v.astype(np.float32))).astype(np.float64)  # noqa: E731
        for k in (3072, 5376, 6144) if ".target sm_8" in ptx else (3072, 5376, 6144, 12288):
            items, item_rows, split, segments = 2, 6, 4, 2
            m, threads = items * item_rows, (k // 64 + 31) // 32 * 32
            x = quant(rng.standard_normal((m, k)) * np.exp(rng.standard_normal(k)))
            scale, shift = (quant(rng.standard_normal((items * segments, k)) * 0.6) for _ in range(2))
            mem = np.zeros(1 << 23, np.uint8)
            at = {}
            pos = 4096
            for name, value in (("x", x), ("scale", scale), ("shift", shift)):
                raw = to16(value.astype(np.float32)).reshape(-1).view(np.uint8)
                mem[pos:pos + len(raw)] = raw
                at[name] = pos
                pos += -(-len(raw) // 4096) * 4096
            at["q"], at["scales"] = pos, pos + m * k
            tensor = {"base": at["x"], "columns": k, "chunks": threads}
            worst = 0
            for affine in (False, True):
                for row in rng.permutation(m)[:rows_checked]:
                    args = [tensor, at["q"], at["scales"], at["x"], k]
                    if affine:
                        args.insert(4, struct.pack("<QQiiif", at["scale"], at["shift"], item_rows, split, segments, EPS))
                    name = "quantize_rms_affine_convrot_runtime" if affine else r"\d+quantize_convrot_runtime"
                    block = Block(ptx, rf"{name}ILb{int(bfloat)}E", threads, args, mem, threads * 256, (int(row), 0, 0)).run()
                    assert not block.races, block.races[:5]
                    v = x[row]
                    if affine:
                        g = row // item_rows * segments + (row % item_rows >= split)
                        v = quant(v / np.sqrt((v * v).mean() + EPS) * (1 + scale[g]) + shift[g])
                    y = hadamard(v)
                    s = mem[at["scales"] + row * 4:][:4].view(np.float32)[0]
                    q = mem[at["q"] + row * k:][:k].view(np.int8).astype(int)
                    expected_scale = np.abs(y).max() / 127
                    assert abs(s / expected_scale - 1) < 2e-3, (s, expected_scale)
                    error = np.abs(q * s - y) / s
                    # Half a step for the code, plus the 16-bit rounding of value, scale and quotient.
                    assert error.max() < (1.6 if bfloat else 0.7), error.max()
                    worst = max(worst, error.max())
            print(f"{'bf16' if bfloat else 'fp16'} K={k}: plain and modulated rows match, max error {worst:.2f} steps, "
                  f"{block.executed} instructions, no unordered shared access")


main()
