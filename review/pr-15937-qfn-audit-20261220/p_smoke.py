import sys, asyncio; sys.path.insert(0, sys.argv[2])
from harness import load, N, IsChanged
c, gu, nodes, DP = load(sys.argv[1])
nodes.NODE_CLASS_MAPPINGS['N'] = N
p = {"1": {"class_type": "N", "inputs": {"a": 1}}, "2": {"class_type": "N", "inputs": {"x": ["1", 0], "b": "s"}}}
ks = c.CacheKeySetInputSignature(DP(p), list(p), IsChanged({}))
asyncio.run(ks.add_keys(list(p)))
print(ks.get_data_key("2"))
