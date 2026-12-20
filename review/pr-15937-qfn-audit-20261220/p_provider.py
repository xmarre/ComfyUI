import sys, os, types, asyncio, importlib.util; sys.path.insert(0, sys.argv[2])
from harness import load, N, IsChanged
c, gu, nodes, DP = load(sys.argv[1])
nodes.NODE_CLASS_MAPPINGS['N'] = N
for m in ('comfy_api', 'comfy_api.latest'):
    sys.modules[m] = types.ModuleType(m); sys.modules[m].__path__ = []
spec = importlib.util.spec_from_file_location('comfy_api.latest._caching', os.path.join(sys.argv[1], 'comfy_api/latest/_caching.py'))
mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
import comfy_execution.cache_provider as cp
def key(p, isc={}):
    ks = c.CacheKeySetInputSignature(DP(p), list(p), IsChanged(isc)); asyncio.run(ks.add_keys(list(p))); return ks.get_data_key(list(p)[-1])
p = {"1": {"class_type": "N", "inputs": {"seed": 5, "cfg": 7.5, "s": "euler", "l": [1, 2]}}, "2": {"class_type": "N", "inputs": {"x": ["1", 0], "b": True}}}
k = key(p)
print("digest", (cp._serialize_cache_key(k) or 'None')[:16], "self_unequal", cp._contains_self_unequal(k), "repr_len", len(repr(k)))
kn = key(p, {"1": float("nan")})
print("nan-ischanged: self_unequal", cp._contains_self_unequal(kn), "| key==rebuild", kn == key(p, {"1": float("nan")}))
ku = key({"1": {"class_type": "N", "inputs": {"t": object()}}, "2": {"class_type": "N", "inputs": {"x": ["1", 0]}}})
print("opaque input key type", type(ku).__name__, "self_unequal", cp._contains_self_unequal(ku), "digest", cp._serialize_cache_key(ku))
