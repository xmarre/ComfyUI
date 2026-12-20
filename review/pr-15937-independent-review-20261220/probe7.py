"""Exact depth cliff + cross-process key determinism under hash-randomization changes."""
import hashlib
import importlib.util
import json
import os
import subprocess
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


def nest(levels):
    value = ["ok"]
    for _ in range(levels - 1):
        value = [value]
    return value


if len(sys.argv) > 1 and sys.argv[1] == "--child":
    base = load("base")
    pr = load("pr")
    payloads = {
        "set_of_str": {"s": {"z", "a", "b", "c"}},
        "set_mixed": {"s": {1, "a", 2.5, None}},
        "nested_dict": {"d": {"b": [1, {"q", "w"}, 3], "a": {"y": True}}},
    }
    out = {}
    for label, payload in payloads.items():
        out[label] = {
            "base": hashlib.sha256(repr(base.to_hashable(payload)).encode()).hexdigest()[:16],
            "pr": hashlib.sha256(repr(pr.to_hashable(payload)).encode()).hexdigest()[:16],
        }
    print(json.dumps(out, sort_keys=True))
    raise SystemExit(0)


def main():
    base = load("base")
    pr = load("pr")

    print("nesting-depth cliff (list-in-list; max_depth=8 in PR):")
    for levels in range(1, 13):
        value = nest(levels)
        b_ok = type(base.to_hashable(value)).__name__ != "Unhashable"
        p_ok = type(pr.to_hashable(value)).__name__ != "Unhashable"
        ic_ok = type(pr._shallow_is_changed_signature(value)).__name__ != "Unhashable"
        print(f"  levels={levels:<3} base_keyed={b_ok!s:5} pr_input_keyed={p_ok!s:5} pr_is_changed_keyed={ic_ok}")

    print("\ncross-process key determinism (digest per PYTHONHASHSEED):")
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        res = subprocess.run([sys.executable, __file__, "--child"], env=env,
                             capture_output=True, text=True)
        data = json.loads(res.stdout.strip().splitlines()[-1])
        print(f"  seed={seed}")
        for label, digests in sorted(data.items()):
            print(f"    {label:14} base={digests['base']} pr={digests['pr']}")


if __name__ == "__main__":
    main()
