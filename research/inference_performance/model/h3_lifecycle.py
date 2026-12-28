"""Conditional cost and memory model of MiniMax-H3 generations.

Inputs are of four kinds, and the output keeps them apart:
  measured   component times of real two-chunk generations on the reference system
  simulated  the schedule of executed and skipped steps, from the real Spectrum runtime
  calculated from operation counts, sizes or CPU measurements
  assumed    a range without direct evidence
An effect is (adverse, favourable) in seconds saved. Negative values are losses. The ends are scenarios,
not bounds, and no change in here was measured on a GPU. The only bound is that a removed cost cannot
save more than it takes.
"""
from dataclasses import dataclass

GIB = 1024 ** 3
BLOCKS = 50

# projection shapes of one block (in, out)
QKV, OUT, FC1, FC2 = (5376, 21504), (7168, 5376), (5376, 28672), (14336, 5376)
PROJECTIONS = (QKV, OUT, FC1, FC2)
MACS = sum(i * o for i, o in PROJECTIONS)
MLP_SHARE = (FC1[0] * FC1[1] + FC2[0] * FC2[1]) / MACS
LINEAR_SHARE = (0.48, 0.66)     # calculated: INT8 projections of one sparse-attention call
NVFP4_SPEEDUP = (1.6, 2.1)      # measured: isolated kernels at H3 shapes, random operands
BF16_COST = (2.0, 4.0)          # assumed: time of a BF16 multiply-accumulate against INT8

# measured seconds of one model call; executed calls; calls that the simulated schedule skips
CHUNK1 = {"low": (8.17, 6, 0), "probe": (8.35, 1, 0), "high": (15.82, 4, 0)}
CHUNK2 = {"low": (10.07, 10, 4), "probe": (10.14, 1, 0), "high": (20.52, 6, 2)}
FORECAST = 7.68 / 6             # measured, before the forecast change (Spectrum PR 138)
SAMPLER_OUTSIDE_CALLS = 33.4    # measured
PREVIEW = 16.6                  # measured step gaps; attributed to the preview by calculation

H3_GIB, TEXT_GIB, VAE_GIB, BACKUP_GIB = 19.53, 21.8, 2.60, 16181 / 1024
FC2_BACKUP_GIB = BLOCKS * FC2[0] * FC2[1] / GIB  # still patched by the VDN adapter
STAGE_PEAK_GIB = 76.9           # measured


def calls(chunk):
    return sum(time * executed for time, executed, _ in chunk.values())


def skipped(chunk):
    return sum(time * skip for time, _, skip in chunk.values()), sum(skip for *_, skip in chunk.values())


@dataclass
class Regime:
    name: str
    total: float            # measured, or calculated from the measured parts
    later_chunks: int = 1
    prompt: bool = True     # text encoder runs
    lora_change: bool = False
    first_load: bool = False


# one later chunk: its calls, its share of the sampler overhead and its decode
LATER_CHUNK = calls(CHUNK2) + SAMPLER_OUTSIDE_CALLS * 0.6 + 17.8
REGIMES = [
    Regime("first generation after start", 463.0 + 45.0, first_load=True),
    Regime("first prompt after a LoRA change", 553.0, lora_change=True),
    Regime("seed only", 446.3, prompt=False),
    Regime("new prompt, two chunks", 463.0),
    Regime("new prompt, one chunk", 463.0 - LATER_CHUNK, later_chunks=0),
    Regime("new prompt, six chunks", 463.0 + 4 * LATER_CHUNK, later_chunks=5),
]


def lora_seconds(rank, linear_seconds):
    """Extra time of a runtime LoRA on all four projections, per generation."""
    share = rank * sum(i + o for i, o in PROJECTIONS) / MACS
    return tuple(share * cost * seconds for cost, seconds in zip(BF16_COST, linear_seconds))


def effects(r):
    n = r.later_chunks
    chunks = 1 + n
    model = calls(CHUNK1) + n * calls(CHUNK2)
    linear = tuple(model * s for s in LINEAR_SHARE)
    rows = []

    def add(name, kind, adverse, favourable):
        rows.append((name, kind, adverse, favourable))

    if r.lora_change:
        add("sampled model profile (Spectrum 137)", "measured gap, CPU test", 40.0, 63.0)
    # A backup that was released has to be read again when the patches change: SSD rate against page cache.
    reread = (BACKUP_GIB / 0.87, BACKUP_GIB / 7.0)
    keep_text_encoder = 10.1 if r.prompt else 3.7
    # A text encoder that is evicted all the same comes from the SSD if the page cache lost its file.
    text_reread = TEXT_GIB / 0.87 - TEXT_GIB / 7.0 if r.prompt else 0.0
    add("file-backed weights (ComfyUI 13)", "calculated", -text_reread - (reread[0] if r.lora_change else 0.0), keep_text_encoder)
    if r.first_load:
        moved = (H3_GIB + TEXT_GIB + VAE_GIB)
        add("threaded reads (ComfyUI 16)", "CPU test, assumed rate", -2.0, moved / 0.87 - moved / 3.0)
    elif r.lora_change:
        add("threaded reads (ComfyUI 16)", "CPU test, assumed rate", -2.0, reread[0] - BACKUP_GIB / 3.0)
    slow, fast = lora_seconds(16, linear)[::-1]
    add("runtime rank 16 LoRA (ComfyUI 17)", "calculated", -slow, (reread[1] if r.lora_change else 0.0) - fast)
    add("block fusion (ComfyUI 14)", "calculated", -0.01 * model, 0.02 * model + 2.5 * chunks)
    add("forecast on the GPU (Spectrum 138)", "measured cost, assumed part", 0.0, 0.8 * FORECAST * 6)
    add("frame copy (ComfyUI 15)", "CPU test", -0.5, 1.5 * chunks)
    if n:
        time, count = skipped(CHUNK2)
        # adverse: the receipts do not match and every step runs. Forecasts are not free.
        add("skip steps after chunk 1 (Flow 113, all stages)", "simulated schedule", 0.0, n * (time - count * FORECAST * 0.2))
    return rows


def options(r):
    n = r.later_chunks
    model = calls(CHUNK1) + n * calls(CHUNK2) - n * skipped(CHUNK2)[0]
    nvfp4 = [model * s * MLP_SHARE * (1 - 1 / v) for s, v in zip(LINEAR_SHARE, NVFP4_SPEEDUP)]
    return [
        ("preview off or one frame (setting)", 0.0, PREVIEW * (1 + n) / 2),
        ("distilled video decoder (setting, other output)", 0.0, 12.0 * (1 + n)),
        ("NVFP4 MLP projections (not implemented, lossy)", *nvfp4),
    ]


def main():
    print(f"MLP {MLP_SHARE:.0%} of the linear work; later chunk {LATER_CHUNK:.0f} s")
    for r in REGIMES:
        print(f"\n{r.name}: {r.total:.0f} s, 2x needs -{r.total / 2:.0f} s")
        adverse = favourable = 0.0
        for name, kind, a, b in effects(r):
            adverse, favourable = adverse + a, favourable + b
            print(f"  {a:+7.1f} {b:+7.1f}  {name} [{kind}]")
        print(f"  {adverse:+7.1f} {favourable:+7.1f}  sum: {r.total / (r.total - adverse):.2f}x to {r.total / (r.total - favourable):.2f}x")
        for name, a, b in options(r):
            favourable += b
            print(f"  {a:+7.1f} {b:+7.1f}  {name}; favourable sum {r.total / (r.total - favourable):.2f}x")

    print("\nruntime LoRA, extra seconds for each two-chunk generation, by total rank")
    linear = tuple((calls(CHUNK1) + calls(CHUNK2)) * s for s in LINEAR_SHARE)
    for rank in (16, 32, 64, 128, 256):
        low, high = lora_seconds(rank, linear)
        change = (BACKUP_GIB / 7.0, BACKUP_GIB / 0.87)
        print(f"  {rank:4d}: {low:4.1f} to {high:4.1f} s; saves time up to {change[0] / high:.1f} to {change[1] / low:.1f} generations for each LoRA change")

    print("\nhigh-stage peak, GiB")
    fused_block = 3 * 86_000 * 5376 * 2 / GIB
    print(f"  measured {STAGE_PEAK_GIB:.1f}; backups on file {STAGE_PEAK_GIB - BACKUP_GIB:.1f}; "
          f"runtime LoRA, VDN fc2 still patched {STAGE_PEAK_GIB - BACKUP_GIB + FC2_BACKUP_GIB:.1f}; "
          f"block fusion a further -{fused_block:.1f} if the block sets the peak")


if __name__ == "__main__":
    main()
