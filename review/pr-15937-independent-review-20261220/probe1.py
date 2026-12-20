"""Independent parity probe: base(8ad078bb) vs PR(72f0ca6d) cache-signature canonicalization.

Loads each revision's caching.py + graph_utils.py with stubbed heavy imports, then compares
to_hashable() behaviour on a corpus of node-input values. The contract under test is the
*functional* one used by the prompt cache:

  K(v1) == K(v2) for two independently deserialized copies of the same value  -> cache hit
  K(v) != K(w) for materially different values                                  -> correct miss
  unstable/opaque values must never produce a reusable key                      -> fail closed
"""
import copy
import hashlib
import importlib.util
import json
import sys
import types
from collections import OrderedDict, namedtuple
from typing import Mapping, Sequence  # noqa: F401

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
    """Load rev/caching.py as a fresh module bound to rev/graph_utils.py."""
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
    return mod, gu


def call(fn, value):
    try:
        return ("ok", fn(value))
    except BaseException as exc:  # RecursionError included
        return ("raise", f"{type(exc).__name__}: {exc}")


def is_fail_closed(result):
    status, payload = result
    if status == "raise":
        return None
    return type(payload).__name__ == "Unhashable"


def key_repr(payload):
    """Deterministic structural serialization of a canonical key (no object identity)."""
    status = type(payload).__name__
    if status == "Unhashable":
        return "UNHASHABLE"
    try:
        return hashlib.sha256(repr(payload).encode()).hexdigest()[:16]
    except Exception as exc:  # pragma: no cover
        return f"repr-fail:{exc}"


NT = namedtuple("NT", ["a", "b"])


class Opaque:
    pass


def corpus():
    deep = []
    node = deep
    for _ in range(39):
        child = []
        node.append(child)
        node = child
    node.append(1)

    cyc = []
    cyc.append(cyc)

    wide = list(range(20000))

    return [
        ("json_nested", {"b": [1, 2.5, "s", True, None], "a": {"x": "y"}}),
        ("tuple_value", (1, "a")),
        ("dict_tuple_key", {(1, 2): "v"}),
        ("ordereddict", OrderedDict([("b", 1), ("a", 2)])),
        ("defaultdict", __import__("collections").defaultdict(int, {"a": 1})),
        ("namedtuple", NT(a=1, b="x")),
        ("numpy_float64", __import__("numpy").float64(1.5)),
        ("numpy_int64", __import__("numpy").int64(7)),
        ("numpy_ndarray", __import__("numpy").arange(4)),
        ("bytearray", bytearray(b"ab")),
        ("deep_40_levels", deep),
        ("self_cycle_list", cyc),
        ("wide_list_20000", wide),
        ("set_mixed_types", {1, "a"}),
        ("frozenset_tuples", frozenset({(1, "a"), (2, "b")})),
        ("complex", complex(1, 2)),
        ("float_nan_in_dict", {"k": float("nan")}),
        ("opaque_object", Opaque()),
        ("long_string", "x" * 5000),
    ]


def main():
    base, _ = load("base")
    pr, _ = load("pr")

    print(f"python={sys.version.split()[0]} hash_seed={sys.flags.hash_randomization}")
    header = f"{'case':22} {'base':10} {'pr':10} {'cross-copy-equal(base)':22} {'cross-copy-equal(pr)':20}"
    print(header)
    print("-" * len(header))

    for name, value in corpus():
        b = call(base.to_hashable, value)
        p = call(pr.to_hashable, value)

        def fmt(res):
            if res[0] == "raise":
                return "RAISE"
            return "failclosed" if is_fail_closed(res) else "keyed"

        # Functional cache-hit property: independently deserialized copy must give an equal key.
        def cross_copy(mod, res):
            if res[0] == "raise":
                return "n/a"
            try:
                clone = json.loads(json.dumps(value)) if _json_safe(value) else copy.deepcopy(value)
            except Exception:
                clone = copy.deepcopy(value)
            r2 = call(mod.to_hashable, clone)
            if r2[0] == "raise":
                return "raise"
            if is_fail_closed(res) or is_fail_closed(r2):
                return "no(failclosed)"
            try:
                return "yes" if res[1] == r2[1] else "NO(unstable)"
            except Exception as exc:
                return f"cmp-err:{type(exc).__name__}"

        print(f"{name:22} {fmt(b):10} {fmt(p):10} {cross_copy(base, b):22} {cross_copy(pr, p):20}")

    # Type-distinctness checks (must differ in both revisions)
    pairs = [
        ("int_vs_bool", {"k": 1}, {"k": True}),
        ("str_vs_bytes", {"k": "1"}, {"k": b"1"}),
        ("list_vs_tuple", {"k": [1, 2]}, {"k": (1, 2)}),
        ("set_vs_list", {"k": {1, 2}}, {"k": [1, 2]}),
        ("float_vs_int", {"k": 1.0}, {"k": 1}),
    ]
    print("\ntype-distinctness (expect differ=True in both):")
    for name, v1, v2 in pairs:
        row = []
        for mod, label in ((base, "base"), (pr, "pr")):
            r1, r2 = call(mod.to_hashable, v1), call(mod.to_hashable, v2)
            if r1[0] == "raise" or r2[0] == "raise":
                row.append(f"{label}=RAISE")
            elif is_fail_closed(r1) or is_fail_closed(r2):
                row.append(f"{label}=failclosed")
            else:
                row.append(f"{label}differ={r1[1] != r2[1]}")
        print(f"  {name:16} " + " ".join(row))

    # Insertion-order insensitivity (both revisions should normalize dict order)
    d1 = {"a": 1, "b": {"c": 2, "d": 3}}
    d2 = {"b": {"d": 3, "c": 2}, "a": 1}
    for mod, label in ((base, "base"), (pr, "pr")):
        r1, r2 = call(mod.to_hashable, d1), call(mod.to_hashable, d2)
        same = (r1[1] == r2[1]) if not (is_fail_closed(r1) or is_fail_closed(r2)) else "failclosed"
        print(f"\ndict-order normalization {label}: equal={same}")

    # Set ordering determinism across two independently built equal sets
    s1 = {1, "a", 2.5, None}
    s2 = {None, 2.5, "a", 1}
    for mod, label in ((base, "base"), (pr, "pr")):
        r1, r2 = call(mod.to_hashable, {"k": s1}), call(mod.to_hashable, {"k": s2})
        same = (r1[1] == r2[1]) if not (is_fail_closed(r1) or is_fail_closed(r2)) else "failclosed"
        print(f"set-order normalization {label}: equal={same}")


def _json_safe(v):
    try:
        json.dumps(v)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
