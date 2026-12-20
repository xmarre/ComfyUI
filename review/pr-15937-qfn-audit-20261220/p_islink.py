import sys; sys.path.insert(0, sys.argv[2])
from harness import load
import numpy as np
c, gu, nodes, DP = load(sys.argv[1])
class L(list): pass
class S(str): pass
cases = {'["1",0]': ["1", 0], '["1",-1]': ["1", -1], '["1",0.0]': ["1", 0.0], '["1",True]': ["1", True],
         '("1",0)': ("1", 0), 'L(["1",0])': L(["1", 0]), '[S("1"),0]': [S("1"), 0], '["1",np.int64(0)]': ["1", np.int64(0)],
         '["1",np.float64(0)]': ["1", np.float64(0)], '[1,0]': [1, 0], '["a","b"]': ["a", "b"]}
print(" ".join(f"{k}={gu.is_link(v)}" for k, v in cases.items()))
