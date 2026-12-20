"""End-to-end cache-key stability with the real DynamicPrompt + real IsChangedCache.

Runs inside a given ComfyUI tree. Builds one prompt, computes signature keys, then rebuilds an
equal prompt from JSON text and computes keys again. Equal keys across the two runs is the
production cache-hit property; Unhashable keys mean the node never reuses cached output.
"""
import asyncio
import json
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


class Producer:
    RETURN_TYPES = ("INT",)
    FUNCTION = "f"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def f(self):
        return (1,)


class Hasher:
    """Legacy node with IS_CHANGED returning a plain string digest."""
    RETURN_TYPES = ("INT",)
    FUNCTION = "f"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING",)}}

    @classmethod
    def IS_CHANGED(cls, text):
        return str(hash(text))[:8] if False else text  # deterministic string value

    def f(self, text):
        return (len(text),)


class Consumer:
    RETURN_TYPES = ("INT",)
    FUNCTION = "f"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("INT",), "cfg": ("FLOAT",), "opts": ("CUSTOM",)}}

    @classmethod
    def IS_CHANGED(cls, value, cfg, opts):
        return [float("nan")]  # force re-run semantics only for this node? (list form)

    def f(self, value, cfg, opts):
        return (value,)


PROMPT = {
    "1": {"class_type": "Producer", "inputs": {}},
    "2": {"class_type": "Hasher", "inputs": {"text": "hello world"}},
    "3": {
        "class_type": "Consumer",
        "inputs": {
            "value": ["1", 0],
            "cfg": 1.5,
            "opts": {"nested": [1, 2, {"deep": "x"}], "flag": True},
        },
    },
}


async def keys_for(prompt_json):
    prompt = json.loads(prompt_json)
    dynprompt = DynamicPrompt(prompt)
    is_changed = execution.IsChangedCache("p1", dynprompt, None)
    keyset = CacheKeySetInputSignature(dynprompt, sorted(prompt), is_changed)
    await keyset.add_keys(sorted(prompt))
    return keyset.keys


def classify(key):
    return "Unhashable" if type(key).__name__ == "Unhashable" else "key"


async def main():
    nodes.NODE_CLASS_MAPPINGS.update({"Producer": Producer, "Hasher": Hasher, "Consumer": Consumer})

    run1 = await keys_for(json.dumps(PROMPT))
    run2 = await keys_for(json.dumps(PROMPT))
    same_prompt_equal = all(run1[nid] == run2[nid] for nid in run1)
    print(f"tree={tree}")
    for nid in sorted(run1):
        print(f"  node {nid}: kind={classify(run1[nid]):10} equal_across_rebuilds={run1[nid] == run2[nid]}")
    print(f"  ALL nodes reusable across prompt rebuilds: {same_prompt_equal}")

    # A materially different prompt must not produce an equal key for node 3.
    changed = json.loads(json.dumps(PROMPT))
    changed["3"]["inputs"]["opts"]["nested"][2]["deep"] = "y"
    run3 = await keys_for(json.dumps(changed))
    print(f"  node 3 key changes when nested input value changes: {run1['3'] != run3['3']}")

    # A link rewired to a different ancestor must change the key.
    rewired = json.loads(json.dumps(PROMPT))
    rewired["3"]["inputs"]["value"] = ["2", 0]
    run4 = await keys_for(json.dumps(rewired))
    print(f"  node 3 key changes when link target changes: {run1['3'] != run4['3']}")

    # IS_CHANGED returning NaN must stay non-reusable (existing semantics).
    nan_prompt = json.loads(json.dumps(PROMPT))
    run5 = await keys_for(json.dumps(nan_prompt))
    print(f"  node 3 (IS_CHANGED -> [nan]) kind={classify(run5['3'])} "
          f"reusable={run5['3'] == run1['3']}")


asyncio.run(main())
