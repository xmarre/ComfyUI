"""Does the PR live re-snapshot see a whole-node replacement during the awaited IS_CHANGED phase?

`comfy_extras/nodes_loop.py:231` replaces a node at runtime with DynamicPrompt.override_node, which
installs a NEW dict rather than mutating inputs in place. This probe performs that replacement while
IsChangedCache-like code awaits, then reports whether the signature failed closed or kept pre-swap values.
"""
import asyncio
import sys

tree = sys.argv[1]
sys.path.insert(0, r"D:\AI Code\comfyui\review-probes\pkgs")
sys.path.insert(0, tree)

from comfy.cli_args import args as _args  # noqa: E402
_args.cpu = True

import nodes  # noqa: E402
from comfy_execution.caching import CacheKeySetInputSignature  # noqa: E402
from comfy_execution.graph import DynamicPrompt  # noqa: E402


class Holder:
    RETURN_TYPES = ("INT",)
    FUNCTION = "f"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("INT",)}}

    def f(self, value):
        return (value,)


class SwappingIsChanged:
    """Awaits once, then replaces node 2 the way nodes_loop does."""

    def __init__(self, dynprompt):
        self.dynprompt = dynprompt

    async def get(self, node_id):
        await asyncio.sleep(0)
        if node_id == "2":
            self.dynprompt.override_node("2", {"class_type": "Holder", "inputs": {"value": 999}})
        return [False]


async def main():
    nodes.NODE_CLASS_MAPPINGS.update({"Holder": Holder})

    prompt = {
        "1": {"class_type": "Holder", "inputs": {"value": 1}},
        "2": {"class_type": "Holder", "inputs": {"value": 2}},
        "3": {"class_type": "Holder", "inputs": {"value": ["2", 0]}},
    }
    dynprompt = DynamicPrompt(prompt)
    keyset = CacheKeySetInputSignature(dynprompt, ["1", "2", "3"], SwappingIsChanged(dynprompt))
    await keyset.add_keys(["1", "2", "3"])

    # Recompute after the swap: does the stored key reflect the new inputs?
    later = CacheKeySetInputSignature(dynprompt, ["2"], SwappingIsChanged(dynprompt))
    await later.add_keys(["2"])
    updated_key = later.keys["2"]

    kind = type(keyset.keys["2"]).__name__
    print(f"tree={tree}")
    print(f"  node 2 key during swap: kind={kind}")
    print(f"  node 2 key equals post-swap key (i.e. stale input accepted): "
          f"{keyset.keys['2'] == updated_key}")
    print(f"  node 3 (descendant of replaced node) kind={type(keyset.keys['3']).__name__}")


asyncio.run(main())
