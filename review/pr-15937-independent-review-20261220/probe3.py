"""Call-count + realistic-shape timing probe for signature construction, base vs PR."""
import asyncio
import importlib.util
import sys
import time
import types

ROOT = r"D:\AI Code\comfyui\review-probes"


def _stub_env():
    for name in ("torch", "nodes", "comfy", "comfy.model_patcher", "comfy.system_memory",
                 "comfy_execution", "comfy_execution.graph"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    sys.modules["comfy.model_patcher"].is_model_patcher_output = lambda o: False
    sys.modules["comfy.system_memory"].virtual_memory_available = lambda: 0
    sys.modules["comfy_execution.graph"].DynamicPrompt = type("DynamicPrompt", (), {})


def load(rev):
    _stub_env()
    gu_name = f"comfy_execution.graph_utils_{rev}"
    spec = importlib.util.spec_from_file_location(gu_name, rf"{ROOT}\{rev}\graph_utils.py")
    gu = importlib.util.module_from_spec(spec)
    sys.modules[gu_name] = gu
    spec.loader.exec_module(gu)
    sys.modules["comfy_execution.graph_utils"] = gu
    name = f"caching_{rev}"
    spec = importlib.util.spec_from_file_location(name, rf"{ROOT}\{rev}\caching.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class DummyNode:
    @staticmethod
    def INPUT_TYPES():
        return {"required": {}}


class FakeDynPrompt:
    def __init__(self, nodes_by_id):
        self._nodes = nodes_by_id

    def has_node(self, node_id):
        return node_id in self._nodes

    def get_node(self, node_id):
        return self._nodes[node_id]


class FakeIsChanged:
    async def get(self, node_id):
        return [False]


def build(n, depth, payload):
    nodes_by_id = {}
    for i in range(n):
        inputs = {"text": "x" * 200, "opts": payload}
        if i:
            inputs["prev"] = [str(i - 1), 0]
        nodes_by_id[str(i)] = {"class_type": "DummyNode", "inputs": inputs}
    return FakeDynPrompt(nodes_by_id)


def instrument(mod):
    """Count outermost to_hashable invocations and total canonicalized primitives."""
    stats = {"top_calls": 0, "inner": 0}
    original = mod.to_hashable

    def wrapper(obj, *a, **kw):
        if stats["inner"] == 0:
            stats["top_calls"] += 1
        stats["inner"] += 1
        try:
            return original(obj, *a, **kw)
        finally:
            stats["inner"] -= 1

    mod.to_hashable = wrapper
    return stats


async def run(mod, n, payload):
    dynprompt = build(n, None, payload)
    mod.nodes.NODE_CLASS_MAPPINGS = {"DummyNode": DummyNode}
    stats = instrument(mod)
    keyset = mod.CacheKeySetInputSignature(dynprompt, sorted(dynprompt._nodes), FakeIsChanged())
    start = time.perf_counter()
    await keyset.add_keys(sorted(dynprompt._nodes))
    elapsed = time.perf_counter() - start
    return elapsed, stats["top_calls"]


def main():
    base = load("base")
    pr = load("pr")
    payload = list(range(50))

    print("outermost to_hashable calls during add_keys (n=120 nodes, list_50 payload each):")
    for mod, name in ((base, "base"), (pr, "pr")):
        elapsed, calls = asyncio.run(run(mod, 120, payload))
        print(f"  {name:5} add_keys={elapsed*1000:8.2f}ms top_level_to_hashable_calls={calls}")

    print("\nrealistic shallow-wide graph (chain depth capped by node count), n=120:")
    for label, pl in (("list_50", list(range(50))), ("str_only", "y" * 400),
                      ("dict_small", {"a": 1, "b": "c"})):
        row = {}
        for mod, name in ((base, "base"), (pr, "pr")):
            samples = [asyncio.run(run(mod, 120, pl))[0] for _ in range(3)]
            row[name] = min(samples)
        print(f"  {label:11} base={row['base']*1000:8.2f}ms pr={row['pr']*1000:8.2f}ms ratio={row['pr']/row['base']:.2f}x")


if __name__ == "__main__":
    main()
