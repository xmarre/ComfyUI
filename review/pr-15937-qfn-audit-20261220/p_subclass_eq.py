# Would "accept primitive subclasses" (QFN F1 fix) be safe? Base accepted them via isinstance.
import sys, asyncio; sys.path.insert(0, sys.argv[2])
from harness import load, N, IsChanged
c, gu, nodes, DP = load(sys.argv[1])
nodes.NODE_CLASS_MAPPINGS['N'] = N
class LooseStr(str):
    def __eq__(self, o): return isinstance(o, str)
    __hash__ = lambda self: 0
def key(isc, inp):
    p = {"1": {"class_type": "N", "inputs": {"a": inp}}, "2": {"class_type": "N", "inputs": {"x": ["1", 0]}}}
    ks = c.CacheKeySetInputSignature(DP(p), list(p), IsChanged({"1": isc})); asyncio.run(ks.add_keys(list(p))); return ks.get_data_key("2")
print("IS_CHANGED LooseStr('v1') vs LooseStr('v2') keys equal:", key(LooseStr("v1"), 0) == key(LooseStr("v2"), 0))
print("input      LooseStr('v1') vs LooseStr('v2') keys equal:", key(None, LooseStr("v1")) == key(None, LooseStr("v2")))
