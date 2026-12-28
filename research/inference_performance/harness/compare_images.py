#!/usr/bin/env python3
"""Compares saved images of each arm with the same seed of a reference arm.

PSNR states pixel distance. A different but valid composition also gives a low
value, so inspect the contact sheets before drawing a quality conclusion.
"""

import argparse
import json
import pathlib
import statistics

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--thumbnail", type=int, default=512)
    args = parser.parse_args()
    images = {}
    for line in open(args.directory / "raw.jsonl"):
        r = json.loads(line)
        if "error" in r or r["round"] != 0 or r["kind"] == "profiled":
            continue
        tag = "{}--{}--r0".format(r["workload"], r["arm"])
        images[r["workload"], r["arm"], r["seed"]] = next((args.directory / "servers" / tag / "output").glob(r["label"] + "_*.png"))
    for workload in sorted({key[0] for key in images}):
        arms = list(dict.fromkeys(key[1] for key in images if key[0] == workload))
        seeds = sorted({key[2] for key in images if key[0] == workload})
        size = args.thumbnail
        sheet = Image.new("RGB", (size * len(arms), size * len(seeds)))
        values = {arm: [] for arm in arms}
        for y, seed in enumerate(seeds):
            reference = np.asarray(Image.open(images[workload, args.reference, seed]).convert("RGB"), dtype=np.float32)
            for x, arm in enumerate(arms):
                image = Image.open(images[workload, arm, seed]).convert("RGB")
                error = float(((np.asarray(image, dtype=np.float32) - reference) ** 2).mean())
                values[arm].append(float("inf") if error == 0 else 10 * np.log10(255 ** 2 / error))
                image.thumbnail((size, size))
                sheet.paste(image, (x * size, y * size))
        sheet.save(args.directory / (workload + "-contact.jpg"), quality=90)
        for arm in arms:
            print("{} {}: median {:.1f} dB, worst {:.1f} dB, by seed {}".format(
                workload, arm, statistics.median(values[arm]), min(values[arm]), ["{:.1f}".format(v) for v in values[arm]]))


if __name__ == "__main__":
    main()
