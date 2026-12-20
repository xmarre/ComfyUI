import sys; sys.path.insert(0, sys.argv[2])
from harness import load
c, gu, nodes, DP = load(sys.argv[1])
for n in (9999, 10000):
    v = [[i] for i in range(n)]
    print(f"outer + {n} inner = {n+1} containers ->", type(c.to_hashable(v)).__name__)
