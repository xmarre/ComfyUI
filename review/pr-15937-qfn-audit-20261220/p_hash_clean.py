# Steady-state cost of hashing every node key (set build), excluding deallocation of earlier objects.
import sys, time, asyncio; sys.path.insert(0, sys.argv[2])
from harness import load, N, IsChanged
c, gu, nodes, DP = load(sys.argv[1]); nodes.NODE_CLASS_MAPPINGS['N'] = N
shapes = {"scalars(4)": lambda: {"seed": 123456, "cfg": 7.5, "name": "euler", "on": True},
          "list200": lambda: {"v": [float(i) for i in range(200)]}}
n = int(sys.argv[3])
for sname, w in shapes.items():
    p = {"0": {"class_type": "N", "inputs": dict(w())}}
    for i in range(1, n): p[str(i)] = {"class_type": "N", "inputs": {"x": [str(i-1), 0], **w()}}
    ks = c.CacheKeySetInputSignature(DP(p), list(p), IsChanged({})); asyncio.run(ks.add_keys(list(p)))
    keys = [ks.get_data_key(k) for k in p]
    first = None; times = []
    for i in range(6):
        t = time.perf_counter(); s = set(keys); dt = time.perf_counter() - t
        if first is None: first = dt
        else: times.append(dt)
        del s
    print(f"n={n} {sname:10s} first set build {first*1e3:8.2f} ms | steady-state min {min(times)*1e3:8.3f} ms")
