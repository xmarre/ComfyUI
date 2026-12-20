"""CPU cost probe: prompt-signature construction, base(8ad078bb) vs PR(72f0ca6d).

Uses each revision's real CacheKeySetInputSignature.add_keys over a linear chain graph,
which is the production shape (every node signature re-canonicalizes its whole ancestry).
"""
import asyncio
import importlib.util
import statistics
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


def build(n, payload):
    nodes_by_id = {}
    for i in range(n):
        inputs = {"text": "x" * 200, "cfg": 1.25, "opts": payload}
        if i:
            inputs["prev"] = [str(i - 1), 0]
        nodes_by_id[str(i)] = {"class_type": "DummyNode", "inputs": inputs}
    return FakeDynPrompt(nodes_by_id)


async def run(mod, n, payload):
    dynprompt = build(n, payload)
    mod.nodes.NODE_CLASS_MAPPINGS = {"DummyNode": DummyNode}
    keyset = mod.CacheKeySetInputSignature(dynprompt, sorted(dynprompt._nodes), FakeIsChanged())
    start = time.perf_counter()
    await keyset.add_keys(sorted(dynprompt._nodes))
    elapsed = time.perf_counter() - start
    failclosed = sum(1 for k in keyset.keys.values() if type(k).__name__ == "Unhashable")
    return elapsed, failclosed


def main():
    base = load("base")
    pr = load("pr")

    payloads = {
        "small_dict": {"a": 1, "b": [1.0, 2.0, 3.0]},
        "list_200": list(range(200)),
        "nested_4x50": {f"k{i}": [float(j) for j in range(50)] for i in range(4)},
    }

    print(f"python={sys.version.split()[0]}")
    for label, payload in payloads.items():
        for n in (150, 400):
            row = {}
            for mod, name in ((base, "base"), (pr, "pr")):
                samples = []
                failed = 0
                for _ in range(3):
                    elapsed, failclosed = asyncio.run(run(mod, n, payload))
                    samples.append(elapsed)
                    failed = failclosed
                row[name] = (min(samples), failed)
            b, p = row["base"][0], row["pr"][0]
            print(f"{label:12} nodes={n:<4} base={b*1000:8.2f}ms pr={p*1000:8.2f}ms "
                  f"ratio={p/b:5.2f}x pr_failclosed_keys={row['pr'][1]}")

    # Single-value canonicalization cost
    big = [float(i) for i in range(20000)]
    print("\nsingle to_hashable(list of 20000 floats):")
    for mod, name in ((base, "base"), (pr, "pr")):
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            key = mod.to_hashable(big)
            samples.append(time.perf_counter() - start)
        ok = type(key).__name__ != "Unhashable"
        print(f"  {name:5} min={min(samples)*1000:7.3f}ms keyed={ok}")

    # Key hashing cost (keys are used as dict keys on every cache lookup)
    print("\nsha256 of repr(key) size proxy:")
    for mod, name in ((base, "base"), (pr, "pr")):
        key = mod.to_hashable({"a": [1.0, 2.0], "b": "s", "c": {"d": True}})
        print(f"  {name:5} len(repr(key))={len(repr(key))}")


if __name__ == "__main__":
    main()
