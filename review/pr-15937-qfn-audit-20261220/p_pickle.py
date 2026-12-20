import sys, pickle, copy, asyncio; sys.path.insert(0, sys.argv[2])
from harness import load, N, IsChanged
c, gu, nodes, DP = load(sys.argv[1]); nodes.NODE_CLASS_MAPPINGS['N'] = N
p = {"1": {"class_type": "N", "inputs": {"a": [1, {"b": 2.5}]}}, "2": {"class_type": "N", "inputs": {"x": ["1", 0]}}}
ks = c.CacheKeySetInputSignature(DP(p), list(p), IsChanged({})); asyncio.run(ks.add_keys(list(p)))
k = ks.get_data_key("2"); k2 = pickle.loads(pickle.dumps(k)); k3 = copy.deepcopy(k)
print(type(k).__name__, k == k2 == k3, hash(k) == hash(k2) == hash(k3), type(k2).__name__)
