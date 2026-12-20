"""Compatibility + semantic-boundary probe.

Checks, against the *current upstream* provider contract (origin/master cache_provider.py):
  1. external cache-key serialization of PR keys vs base keys (upgrade invalidation);
  2. _contains_self_unequal handling of PR fail-closed and NaN-bearing keys;
  3. IS_CHANGED payload boundaries (_shallow_is_changed_signature budget/depth) vs base;
  4. depth-limit consistency for structurally equal values reached in different orders.
"""
import ast
import hashlib
import importlib.util
import json
import sys
import types

ROOT = r"D:\AI Code\comfyui\review-probes"
MASTER_CACHE_PROVIDER = r"D:\AI Code\comfyui\review-probes\master\cache_provider.py"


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


def load_provider():
    _stub_env()
    api = types.ModuleType("comfy_api.latest._caching")
    api.CacheProvider = object
    api.CacheContext = object
    api.CacheValue = object
    sys.modules["comfy_api"] = types.ModuleType("comfy_api")
    sys.modules["comfy_api.latest"] = types.ModuleType("comfy_api.latest")
    sys.modules["comfy_api.latest._caching"] = api
    spec = importlib.util.spec_from_file_location("cache_provider_master", MASTER_CACHE_PROVIDER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cache_provider_master"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    base = load("base")
    pr = load("pr")
    provider = load_provider()

    print(f"python={sys.version.split()[0]} hash_randomization={sys.flags.hash_randomization} "
          f"PYTHONHASHSEED={__import__('os').environ.get('PYTHONHASHSEED')}")

    # 1. external provider key digests (sha256 of canonical JSON) base vs PR
    value = {"text": "hello", "cfg": 1.5, "steps": 20, "opts": {"a": [1, 2]}}
    kb = base.to_hashable([["DummyNode", False], [("cfg", 1.5), ("opts", {"a": [1, 2]}), ("text", "hello"), ("steps", 20)]])
    # PR signature shape: tuple of per-node tuples (already canonicalized values)
    kp = pr.to_hashable([["DummyNode", False], [("cfg", 1.5), ("opts", {"a": [1, 2]}), ("text", "hello"), ("steps", 20)]])
    db = provider._serialize_cache_key(kb)
    dp = provider._serialize_cache_key(kp)
    print(f"\nexternal cache key digest for the same node inputs:")
    print(f"  base={db}")
    print(f"  pr  ={dp}")
    print(f"  identical={db == dp}   (False => one-time external cache invalidation on upgrade)")

    # 2. provider compatibility with PR key kinds
    cases = {
        "stable_key": pr.to_hashable({"a": 1}),
        "nan_value_key": pr.to_hashable({"a": float("nan")}),
        "failclosed_key": pr.Unhashable(),
        "opaque_nested_key": base.to_hashable({"a": object()}),
    }
    print("\nprovider handling of PR key kinds:")
    for label, key in cases.items():
        try:
            digest = provider._serialize_cache_key(key)
        except Exception as exc:
            digest = f"raise {type(exc).__name__}"
        print(f"  {label:20} self_unequal={provider._contains_self_unequal(key)!s:5} "
              f"digest={'None' if digest is None else digest}")

    # 3. IS_CHANGED payload boundary (IsChangedCache always returns a list of per-batch results)
    payloads = {
        "list_of_1_hex": ["a" * 64],
        "list_of_false": [False],
        "list_of_nan": [float("nan")],
        "batch_70_hashes": ["h%d" % i for i in range(70)],
        "batch_20_dicts": [{"i": i, "h": "x"} for i in range(20)],
        "batch_70_tuples": [(i, "x") for i in range(70)],
        "deep_nested": [[[[[[[[["deep"]]]]]]]]],
        "numpy_scalar_batch": [__import__("numpy").float64(1.5)],
    }
    print("\nIS_CHANGED value canonicalization (base embeds raw list in signature; PR uses _shallow_is_changed_signature):")
    for label, payload in payloads.items():
        b_key = base.to_hashable(["DummyNode", payload])
        p_sig = pr._shallow_is_changed_signature(payload)
        p_fail = type(p_sig).__name__ == "Unhashable"

        def stable(mod_call):
            first = mod_call()
            second = mod_call()
            if type(first).__name__ == "Unhashable" or type(second).__name__ == "Unhashable":
                return "failclosed"
            try:
                return "stable" if first == second else "UNSTABLE(never hits)"
            except Exception:
                return "cmp-error"

        b_stable = stable(lambda: base.to_hashable(["DummyNode", payload]))
        p_stable = stable(lambda: pr._shallow_is_changed_signature(payload))
        print(f"  {label:18} base_key={b_stable:22} pr_is_changed={'failclosed' if p_fail else p_stable}")

    # 4. depth-limit consistency: same content, different dict insertion order
    shared = [1, 2]
    deepish = {"leaf": shared}
    for _ in range(30):
        deepish = {"wrap": deepish}
    shallow_first = {"aa": shared, "zz": deepish}   # 'aa' visited first -> memoized shallow result reused deep
    deep_first = {"zz": deepish, "aa": shared}
    r1 = pr.to_hashable(shallow_first)
    r2 = pr.to_hashable(shallow_first)
    r3 = pr.to_hashable(deep_first)
    f1 = type(r1).__name__ == "Unhashable"
    f3 = type(r3).__name__ == "Unhashable"
    print(f"\ndepth-limit memo consistency (depth 32 limit, shared container at depth ~33 in one branch):")
    print(f"  shallow-first failclosed={f1}  deep-first failclosed={f3}  "
          f"equal_when_both_keyed={'n/a' if f1 or f3 else r1 == r3}")
    print(f"  base same values: equal={base.to_hashable(shallow_first) == base.to_hashable(deep_first)}")


if __name__ == "__main__":
    main()
