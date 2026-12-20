# Compare key stability (rebuild twice -> equal?) for IS_CHANGED values and input values, base vs PR.
import sys, asyncio, collections, json
sys.path.insert(0, sys.argv[2])
from harness import load, N, IsChanged
import numpy as np
c, gu, nodes, DP = load(sys.argv[1])
nodes.NODE_CLASS_MAPPINGS['N'] = N

def build(prompt_factory, isc_factory):
    p = prompt_factory()
    ks = c.CacheKeySetInputSignature(DP(p), list(p), IsChanged(isc_factory()))
    asyncio.run(ks.add_keys(list(p)))
    return ks.get_data_key("2")

def status(pf, isf=lambda: {}):
    try:
        k1, k2 = build(pf, isf), build(pf, isf)
    except Exception as e:
        return "RAISE " + type(e).__name__
    return "keyed" if k1 == k2 else "MISS"

def nest(d, leaf=1):
    v = leaf
    for _ in range(d): v = [v]
    return v

class S(str): pass
NT = collections.namedtuple("NT", "a b")
ischanged = {
  "float": lambda: 1.5, "np.float64": lambda: np.float64(1.5), "str_sub": lambda: S("h"),
  "np.int64": lambda: np.int64(3), "bytes": lambda: b"\x01",
  "tuples_63": lambda: [(i,) for i in range(63)], "tuples_64": lambda: [(i,) for i in range(64)],
  "depth_7": lambda: nest(6), "depth_8": lambda: nest(7), "depth_9": lambda: nest(8),
  "dict_strkeys": lambda: {"a": 1, "b": [1, 2]}, "list_of_np": lambda: [np.float64(1.0)],
}
inputs = {
  "OrderedDict": lambda: collections.OrderedDict(a=1), "defaultdict": lambda: collections.defaultdict(int, a=1),
  "namedtuple": lambda: NT(1, 2), "bytearray": lambda: bytearray(b"x"), "tuplekey_dict": lambda: {(1, 2): 3},
  "np.float64": lambda: np.float64(0.5), "str_sub": lambda: S("x"),
  "depth_31": lambda: nest(30), "depth_32": lambda: nest(31), "depth_33": lambda: nest(32),
  "containers_9999": lambda: [[i] for i in range(9998)], "containers_10000": lambda: [[i] for i in range(9999)],
  "selfref": lambda: (lambda l: (l.append(l), l)[1])([]),
  "set_mixed": lambda: {1, "a", 2.5}, "frozenset": lambda: frozenset({1, 2}),
  "list_vs_tuple_same?": None,
}
for name, f in ischanged.items():
    pf = lambda: {"1": {"class_type": "N", "inputs": {"a": 1}}, "2": {"class_type": "N", "inputs": {"x": ["1", 0]}}}
    print(f"IS_CHANGED[node1] {name:16s} -> {status(pf, lambda f=f: {'1': f()})}")
for name, f in inputs.items():
    if f is None: continue
    pf = lambda f=f: {"1": {"class_type": "N", "inputs": {"a": f()}}, "2": {"class_type": "N", "inputs": {"x": ["1", 0]}}}
    print(f"input[node1]      {name:16s} -> {status(pf)}")
# false-hit check: distinct values that base conflated
def key_for(v):
    return build(lambda: {"1": {"class_type": "N", "inputs": {"a": v}}, "2": {"class_type": "N", "inputs": {"x": ["1", 0]}}}, lambda: {})
for a, b in [(1, True), ([1, 2], (1, 2)), (1, 1.0), ({"a": 1}, [("a", 1)]), (0.0, -0.0)]:
    print(f"collide {a!r:12} vs {b!r:12}: {key_for(a) == key_for(b)}")
