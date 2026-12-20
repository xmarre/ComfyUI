"""Signature-path behaviour for dangling links and NOT_IDEMPOTENT nodes (validation bypassed)."""
import asyncio
import sys

tree = sys.argv[1]
sys.path.insert(0, r"D:\AI Code\comfyui\review-probes\pkgs")
sys.path.insert(0, tree)

from comfy.cli_args import args as _args  # noqa: E402
_args.cpu = True

import nodes  # noqa: E402
import execution  # noqa: E402
from comfy_execution.caching import CacheKeySetInputSignature  # noqa: E402
from comfy_execution.graph import DynamicPrompt  # noqa: E402


class Plain:
    RETURN_TYPES = ("INT",)
    FUNCTION = "f"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("INT",)}}

    def f(self, value):
        return (value,)


class Impotent:
    NOT_IDEMPOTENT = True
    RETURN_TYPES = ("INT",)
    FUNCTION = "f"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("INT",)}}

    def f(self, value):
        return (value,)


class FakeIsChanged:
    async def get(self, node_id):
        return [False]


async def keys_for(prompt):
    dynprompt = DynamicPrompt(prompt)
    keyset = CacheKeySetInputSignature(dynprompt, sorted(prompt), FakeIsChanged())
    await keyset.add_keys(sorted(prompt))
    return keyset.keys


async def main():
    nodes.NODE_CLASS_MAPPINGS.update({"Plain": Plain, "Impotent": Impotent})

    dangling = {
        "1": {"class_type": "Plain", "inputs": {"value": ["ghost", 0]}},
    }
    try:
        keys = await keys_for(dangling)
        kind = type(keys["1"]).__name__
        print(f"dangling link ['ghost', 0]: result={kind}")
    except BaseException as exc:
        print(f"dangling link ['ghost', 0]: RAISED {type(exc).__name__}: {exc}")

    imp = {"7": {"class_type": "Impotent", "inputs": {"value": 3}}}
    k1 = await keys_for(imp)
    k2 = await keys_for(imp)
    equal = k1["7"] == k2["7"]
    kind = type(k1["7"]).__name__
    print(f"NOT_IDEMPOTENT node: kind={kind} equal_across_rebuilds={equal} (expected False: node id in key)")

    # same node id, different widget value -> must differ
    other = {"7": {"class_type": "Impotent", "inputs": {"value": 4}}}
    k3 = await keys_for(other)
    print(f"NOT_IDEMPOTENT node value change detected: {k1['7'] != k3['7']}")


asyncio.run(main())
