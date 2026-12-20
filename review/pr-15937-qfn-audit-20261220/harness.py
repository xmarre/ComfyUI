import sys, types, os, importlib
def load(tree):
    tree = os.path.abspath(tree)
    sys.path.insert(0, tree)
    def stub(name, **attrs):
        m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m
    stub('torch', Tensor=type('Tensor', (), {}))
    stub('comfy'); stub('comfy.model_patcher', is_model_patcher_output=lambda *a, **k: False)
    stub('comfy.system_memory', virtual_memory_available=lambda: 1 << 40)
    class DynamicPrompt:
        def __init__(self, prompt): self.p = prompt
        def has_node(self, nid): return nid in self.p
        def get_node(self, nid): return self.p[nid]
        def get_original_prompt(self): return self.p
        def all_node_ids(self): return set(self.p)
    stub('comfy_execution.graph', DynamicPrompt=DynamicPrompt)
    nodes = stub('nodes', NODE_CLASS_MAPPINGS={})
    if os.path.exists(os.path.join(tree, 'comfy_execution/utils.py')):
        pass
    import comfy_execution.graph_utils as gu
    import comfy_execution.caching as c
    return c, gu, nodes, DynamicPrompt

class N:  # trivial node class
    RETURN_TYPES = ("X",)
    @classmethod
    def INPUT_TYPES(cls): return {"required": {}}

class IsChanged:
    def __init__(self, vals): self.vals = vals
    async def get(self, nid): return self.vals.get(nid, None)
