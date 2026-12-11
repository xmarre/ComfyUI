"""Krea 2 projection dispatch and compatibility with ordinary mixed precision."""
import json
from unittest.mock import patch

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy import ops
from comfy.ldm.krea2 import model
from comfy.quant_ops import QuantizedTensor
from comfy.utils import convert_old_quants


def load(module, device):
    layers = {}
    sd = {}
    for name, linear in module.named_children():
        if isinstance(linear, ops.MixedPrecisionOp):
            value = torch.randn(linear.out_features, linear.in_features, dtype=torch.float16, device=device)
            w = QuantizedTensor.from_float(value, "TensorWiseINT8Layout", per_channel=True,
                                           convrot=True, convrot_groupsize=256)
            sd[name + ".weight"] = w._qdata
            sd[name + ".weight_scale"] = w._params.scale
            layers[name] = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    sd, _ = convert_old_quants(sd, metadata={"_quantization_metadata": json.dumps({"layers": layers})})
    module.load_state_dict(sd, strict=False)


@pytest.mark.parametrize("kind", ["mlp", "attention"])
@torch.inference_mode()
def test_projection_group(kind, monkeypatch):
    operations = ops.mixed_precision_ops({}, compute_dtype=torch.float16)
    if kind == "mlp":
        m = model.SwiGLU(768, 2, operations=operations, device="cpu")
        members = m.gate, m.up
    else:
        m = model.Attention(768, 6, 2, operations=operations, device="cpu")
        members = m.wq, m.wk, m.wv, m.gate
    load(m, "cpu")
    x = torch.randn(1, 5, 768, dtype=torch.float16)
    expected = tuple(layer(x) for layer in members)
    calls = []

    def provider(src, weights):
        assert src is x
        calls.append(len(weights))
        return tuple(torch.nn.functional.linear(src, w) for w in weights)

    layout = members[0].weight.layout_cls
    monkeypatch.setattr(layout, "linear_shared_input", staticmethod(provider), raising=False)
    project = operations.Linear.shared_int8_input
    actual = project(x, members)
    assert calls == [len(members)]
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
    for member in members:
        for name, value in (("pre_quant_scale", 1.), ("_full_precision_mm", True),
                            ("weight_function", [lambda v: v]), ("comfy_force_cast_weights", True),
                            ("forward", lambda v: v)):
            with patch.object(member, name, value, create=True):
                assert project(x, members) is NotImplemented
        with member.register_forward_pre_hook(lambda *args: None):
            assert project(x, members) is NotImplemented
    with torch.nn.modules.module.register_module_forward_hook(lambda *args: None):
        assert project(x, members) is NotImplemented
    with torch.inference_mode(False):
        assert project(x, members) is NotImplemented
    assert calls == [len(members)]
    if kind == "mlp":
        monkeypatch.setattr(model, "_SHARE_INT8", False)
        control = m(x)
        monkeypatch.setattr(model, "_SHARE_INT8", True)
        monkeypatch.setattr(model, "_project_group", lambda src, *mods: project(src, mods))
        assert torch.equal(m(x), control)
        with m.up.register_forward_hook(lambda *args: calls.append("hook")):
            assert torch.equal(m(x), control)
        assert calls == [2, 2, "hook"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_cuda_swiglu(monkeypatch):
    m = model.SwiGLU(768, 2, operations=ops.mixed_precision_ops({}, compute_dtype=torch.float16), device="cuda")
    load(m, "cuda")
    if not hasattr(m.gate.weight.layout_cls, "linear_shared_input"):
        pytest.skip("Kitchen provider unavailable")
    x = torch.randn(1, 257, 768, device="cuda", dtype=torch.float16)
    monkeypatch.setattr(model, "_SHARE_INT8", False)
    expected = m(x)
    monkeypatch.setattr(model, "_SHARE_INT8", True)
    with patch.object(model, "_report_group") as report:
        assert torch.equal(m(x), expected)
        report.assert_called_once_with(768, 2, True)
