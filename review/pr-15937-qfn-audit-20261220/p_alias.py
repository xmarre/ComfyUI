# Shared-reference DAG: d containers, 2^d logical leaves. Does the PR budget bound total work?
import sys, time, asyncio; sys.path.insert(0, sys.argv[2])
from harness import load, N, IsChanged
c, gu, nodes, DP = load(sys.argv[1])
nodes.NODE_CLASS_MAPPINGS['N'] = N
def dag(d):
    v = [0]
    for _ in range(d): v = [v, v]
    return v
for d in [int(x) for x in sys.argv[3].split(',')]:
    t = time.perf_counter(); k = c.to_hashable(dag(d)); t1 = time.perf_counter() - t
    if type(k).__name__ == 'Unhashable':
        print(f"d={d}: to_hashable {t1*1e3:.1f} ms -> Unhashable"); continue
    t = time.perf_counter(); hash(k); t2 = time.perf_counter() - t
    t = time.perf_counter(); hash(k); t3 = time.perf_counter() - t
    k2 = c.to_hashable(dag(d)); t = time.perf_counter(); eq = (k == k2); t4 = time.perf_counter() - t
    print(f"d={d}: to_hashable {t1*1e3:.1f} ms, hash#1 {t2*1e3:.1f} ms, hash#2 {t3*1e3:.1f} ms, eq-distinct {t4*1e3:.1f} ms ({eq})")
