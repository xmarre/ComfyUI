"""Boundary + parity probe: ancestry order, budgets, big ints, cross-process key stability."""
import asyncio
import hashlib
import importlib.util
import json
import sys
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


GRAPHS = {
    "chain": {"1": {}, "2": {"a": ["1", 0]}, "3": {"a": ["2", 0]}},
    "diamond": {"1": {}, "2": {"a": ["1", 0]}, "3": {"a": ["1", 0]}, "4": {"a": ["2", 0], "b": ["3", 0]}},
    "multi_output_links": {"1": {}, "2": {"a": ["1", 1], "b": ["1", 0]}, "3": {"a": ["2", 0], "b": ["1", 2]}},
    "shared_ancestor_two_paths": {
        "1": {}, "2": {"a": ["1", 0]}, "3": {"b": ["2", 0]}, "4": {"c": ["3", 0], "d": ["1", 0]},
    },
    "reverse_key_order": {"1": {}, "2": {"zeta": ["1", 0], "alpha": ["1", 1]}},
    "self_loop": {"1": {"a": ["1", 0]}},
}


def ancestry(mod, graph):
    nodes_by_id = {nid: {"class_type": "DummyNode", "inputs": dict(ins)} for nid, ins in graph.items()}
    dynprompt = FakeDynPrompt(nodes_by_id)
    mod.nodes.NODE_CLASS_MAPPINGS = {"DummyNode": DummyNode}
    keyset = mod.CacheKeySetInputSignature(dynprompt, sorted(nodes_by_id), FakeIsChanged())
    return keyset.get_ordered_ancestry(dynprompt, max(nodes_by_id))


def main():
    base = load("base")
    pr = load("pr")

    print("(a) get_ordered_ancestry parity (ancestors order + mapping):")
    for label, graph in GRAPHS.items():
        b_anc, b_map = ancestry(base, graph)
        p_anc, p_map = ancestry(pr, graph)
        same = (b_anc == p_anc) and (b_map == p_map)
        print(f"  {label:28} ancestors_equal={same!s:5} base={b_anc} pr={p_anc}")

    print("\n(b) container-visit budget (list of N empty lists; base vs PR):")
    for n in (10, 63, 64, 100, 9999, 10000, 10001, 20000):
        value = [[] for _ in range(n)]
        b = base.to_hashable(value)
        p = pr.to_hashable(value)
        bf = type(b).__name__ == "Unhashable"
        pf = type(p).__name__ == "Unhashable"
        print(f"  n={n:<6} base_keyed={not bf!s:5} pr_keyed={not pf!s:5}")

    print("\n(c) big integers (>4300 digits, sys.get_int_max_str_digits=%d):" % sys.get_int_max_str_digits())
    huge = 10 ** 5000
    for label, value in (("int_value", {"k": huge}), ("int_dict_key", {huge: "v"}),
                         ("mixed_huge_keys", {huge: 1, 7: 2})):
        b = base.to_hashable(value)
        p = pr.to_hashable(value)
        bf = type(b).__name__ == "Unhashable"
        pf = type(p).__name__ == "Unhashable"
        print(f"  {label:18} base_keyed={not bf!s:5} pr_keyed={not pf!s:5}")

    print("\n(d) IS_CHANGED payload budget (_shallow_is_changed_signature):")
    for label, payload in (
        ("tuples_63", [(i, "x") for i in range(63)]),
        ("tuples_64", [(i, "x") for i in range(64)]),
        ("tuples_70", [(i, "x") for i in range(70)]),
        ("dicts_20", [{"i": i} for i in range(20)]),
        ("depth8", [[[[[[[["ok"]]]]]]]]),
        ("depth9", [[[[[[[[["ok"]]]]]]]]]),
    ):
        b = base.to_hashable(["DummyNode", payload])
        p = pr._shallow_is_changed_signature(payload)
        print(f"  {label:12} base_keyed={type(b).__name__ != 'Unhashable'!s:5} "
              f"pr_keyed={type(p).__name__ != 'Unhashable'!s:5}")

    print("\n(e) cross-process key digest (same value, this process):")
    samples = {
        "set_input": {"mask": {1, "a", 2.5, None}},
        "dict_input": {"b": [1, 2], "a": {"y": True, "x": "s"}},
        "mixed_set_dict": {"s": {"z", "a", "b"}, "d": {2: [3, {4, 5}]}},
    }
    for label, value in samples.items():
        digest = hashlib.sha256(repr(pr.to_hashable(value)).encode()).hexdigest()[:16]
        bdigest = hashlib.sha256(json.dumps(__import__("json").loads("null")).encode()).hexdigest()[:16]
        print(f"  {label:16} pr_digest={digest}")


if __name__ == "__main__":
    main()
