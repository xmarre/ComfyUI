#!/usr/bin/env python3
"""Summarizes raw.jsonl and compares saved latents between arms."""

import argparse
import json
import pathlib
import statistics


def spread(values):
    return "{:.3f} [{:.3f}, {:.3f}] n={}".format(statistics.median(values), min(values), max(values), len(values))


def warm_call(record):
    """Median device time of the model calls after the first two, which may trace or capture graphs."""
    calls = record["probe"]["calls"]
    return statistics.median(c["device_s"] for c in (calls[2:] or calls))


def latent_difference(left, right):
    import torch
    rows = []
    for a, b in zip(torch.load(left, weights_only=True), torch.load(right, weights_only=True), strict=True):
        a, b = a.double(), b.double()
        error = (a - b).norm() / a.norm()
        rows.append("{:.3e}{}".format(error.item(), " identical" if torch.equal(a, b) else ""))
    return ", ".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--reference", help="arm that latents are compared against")
    args = parser.parse_args()
    records = [json.loads(line) for line in open(args.directory / "raw.jsonl")]
    groups = {}
    for record in records:
        groups.setdefault((record["workload"], record["arm"]), []).append(record)

    print("| workload | arm | warm prompt s | warm sample s | warm model call s | cold prompt s | peak device MiB | peak torch reserved MiB | errors |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (workload, arm), rows in groups.items():
        good = [r for r in rows if "error" not in r]
        warm = [r for r in good if r["kind"] == "warm"]
        cold = [r for r in good if r["kind"] == "cold"]
        probed = [r for r in warm if "probe" in r]
        device = [r["device"]["memory_mib"]["max"] for r in good if "memory_mib" in r.get("device", {})]
        reserved = [r["probe"].get("torch_peak_reserved", 0) / 2**20 for r in probed]
        print("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            workload, arm,
            spread([r["prompt_wall_s"] for r in warm]) if warm else "-",
            spread([r["probe"]["sample_wall_s"] for r in probed]) if probed else "-",
            spread([warm_call(r) for r in probed]) if probed else "-",
            spread([r["prompt_wall_s"] for r in cold]) if cold else "-",
            "{:.0f}".format(max(device)) if device else "-",
            "{:.0f}".format(max(reserved)) if reserved else "-",
            len(rows) - len(good)))

    if not args.reference:
        return
    print("\nRelative L2 difference of the sampled latent, same seed, reference `{}`:\n".format(args.reference))
    latents = {(r["workload"], r["arm"], r["round"], r["index"]): args.directory / "probe" / (r["label"] + ".latent.pt")
               for r in records if "probe" in r and r["kind"] == "warm"}
    for (workload, arm, round_index, index), path in latents.items():
        reference = latents.get((workload, args.reference, 0, index))
        if reference is None or reference == path:
            continue
        print("- {} / {} / round {} / run {}: {}".format(workload, arm, round_index, index, latent_difference(reference, path)))


if __name__ == "__main__":
    main()
