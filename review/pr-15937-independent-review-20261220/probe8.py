"""External-provider key digests (upstream cache_provider._serialize_cache_key) per process."""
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


def load(mod_name, path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


if len(sys.argv) > 1 and sys.argv[1] == "--child":
    _stub_env()
    api = types.ModuleType("comfy_api.latest._caching")
    api.CacheProvider = object
    api.CacheContext = object
    api.CacheValue = object
    for name in ("comfy_api", "comfy_api.latest"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["comfy_api.latest._caching"] = api

    provider = load("cache_provider_master", rf"{ROOT}\master\cache_provider.py")

    out = {}
    for rev in ("base", "pr"):
        _stub_env()
        gu = load(f"gu_{rev}", rf"{ROOT}\{rev}\graph_utils.py")
        sys.modules["comfy_execution.graph_utils"] = gu
        caching = load(f"caching_{rev}", rf"{ROOT}\{rev}\caching.py")
        value = {"d": {"b": [1, [2, 3]], "a": {"y": True}}, "s": "abc"}
        key = caching.to_hashable([["DummyNode", False], [("d", value["d"]), ("s", value["s"])]])
        out[rev] = provider._serialize_cache_key(key)
    print(json.dumps(out, sort_keys=True))
    raise SystemExit(0)


for seed in ("0", "1", "12345"):
    env = dict(os.environ, PYTHONHASHSEED=seed)
    res = subprocess.run([sys.executable, __file__, "--child"], env=env, capture_output=True, text=True)
    data = json.loads(res.stdout.strip().splitlines()[-1])
    print(f"seed={seed:6} provider_digest base={data['base']} pr={data['pr']}")

