# PR 15937 audit probes

Probes load `comfy_execution/caching.py` and `graph_utils.py` from a given checkout with
`torch`, `comfy.model_patcher`, `comfy.system_memory`, `comfy_execution.graph` and `nodes` stubbed.

Run from this directory, passing the checkout to test and this directory:

    python3 -I p_boundaries.py <checkout> .
    python3 -I p_alias.py <checkout> . 12,16,20
    python3 -I p_perf.py <checkout> . 50,150,300
    python3 -I p_provider.py <checkout> .    # needs comfy_execution/cache_provider.py (current master)

`results.txt` holds the outputs for base `8ad078bb`, PR `72f0ca6d`, master `3c786618`
and the PR merged onto master.
