"""Blob-level line-ending and whitespace check for the PR's changed files."""
import subprocess

FILES = [
    "comfy_execution/caching.py",
    "comfy_execution/graph_utils.py",
    "execution.py",
    "tests-unit/execution_test/test_caching.py",
    "tests-unit/execution_test/test_graph_utils.py",
    "tests-unit/execution_test/test_link_validation.py",
]
REVS = ["pr-15937-independent-review-20261220-mirror", "8ad078bb"]

for rev in REVS:
    for f in FILES:
        data = subprocess.run(["git", "show", f"{rev}:{f}"], capture_output=True, cwd=r"D:\AI Code\comfyui\ComfyUI").stdout
        if not data:
            print(f"{rev[:12]} {f:48} MISSING")
            continue
        cr = data.count(b"\r")
        trailing_ws = sum(1 for line in data.split(b"\n") if line.rstrip(b"\r").strip() == b"" and line not in (b"", b"\r"))
        tabs = data.count(b"\t")
        print(f"{rev[:12]} {f:48} CR={cr:<5} lines_with_trailing_ws_after_cr={trailing_ws:<3} tabs={tabs}")
