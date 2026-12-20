# Key build time (add_keys) and per-lookup hash cost of the deepest key, chain graphs.
import sys, time, asyncio; sys.path.insert(0, sys.argv[2])
from harness import load, N, IsChanged
c, gu, nodes, DP = load(sys.argv[1])
nodes.NODE_CLASS_MAPPINGS['N'] = N
def chain(n, widget):
    p = {"0": {"class_type": "N", "inputs": dict(widget())}}
    for i in range(1, n):
        p[str(i)] = {"class_type": "N", "inputs": {"x": [str(i-1), 0], **widget()}}
    return p
shapes = {
  "scalars(4)": lambda: {"seed": 123456, "cfg": 7.5, "name": "euler", "on": True},
  "list200": lambda: {"v": [float(i) for i in range(200)]},
}
for n in [int(x) for x in sys.argv[3].split(',')]:
    for sname, w in shapes.items():
        best = 1e9
        for _ in range(3):
            p = chain(n, w); ks = c.CacheKeySetInputSignature(DP(p), list(p), IsChanged({}))
            t = time.perf_counter(); asyncio.run(ks.add_keys(list(p))); best = min(best, time.perf_counter() - t)
        keys = [ks.get_data_key(k) for k in p]
        t = time.perf_counter()
        for _ in range(5): s = set(keys)          # what _clean_cache does per call
        th = (time.perf_counter() - t) / 5
        t = time.perf_counter(); s = set(keys); th1 = time.perf_counter() - t
        print(f"n={n:4d} {sname:10s} add_keys {best*1e3:9.1f} ms | hash all keys (set build) {th*1e3:8.2f} ms")
