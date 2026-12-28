"""Krea 2 blocks with normalization, modulation, gates and residuals fused into INT8 projections."""
import json
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy import ops
from comfy.ldm.krea2 import model
from comfy.quant_ops import QuantizedTensor, get_layout_class
from comfy.utils import convert_old_quants
from comfy.weight_adapter.bypass import BypassForwardHook
from comfy.weight_adapter.lora import LoRAAdapter

LAYOUT = get_layout_class("TensorWiseINT8Layout")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16
LINEARS = ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down")
TOKENS = 24
# Each route is within 0.7% of an fp32 evaluation in bf16, with independent rounding.
TOLERANCE = 1.5e-2

requires_prepared_rows = pytest.mark.skipif(
    not hasattr(LAYOUT, "prepare_rms_adaln_input"), reason="comfy-kitchen cannot prepare modulated INT8 rows")


def make_block(features=1024):
    torch.manual_seed(0)
    block = model.SingleStreamBlock(features, features // 128, 4, kvheads=features // 512, device="cpu",
                                    operations=ops.mixed_precision_ops({}, compute_dtype=DTYPE))
    sd, layers = {}, {}
    for name, value in block.named_parameters():
        if name.endswith("scale") or name == "mod.lin":
            sd[name] = torch.randn_like(value, dtype=DTYPE) * 0.2
    for name in LINEARS:
        linear = block.get_submodule(name)
        value = torch.randn(linear.out_features, linear.in_features) / linear.in_features ** 0.5
        weight = QuantizedTensor.from_float(value.to(DTYPE), "TensorWiseINT8Layout", per_channel=True,
                                            convrot=True, convrot_groupsize=256)
        sd[name + ".weight"], sd[name + ".weight_scale"] = weight._qdata, weight._params.scale
        layers[name] = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    sd, _ = convert_old_quants(sd, metadata={"_quantization_metadata": json.dumps({"layers": layers})})
    block.load_state_dict(sd, strict=False, assign=True)
    return block.to(DEVICE)


def make_inputs(batch=1, split=None, features=1024):
    torch.manual_seed(1)
    x = torch.randn(batch, TOKENS, features, dtype=DTYPE, device=DEVICE)
    vec = torch.randn(batch * (1 if split is None else 2), 1, 6 * features, dtype=DTYPE, device=DEVICE) * 0.3
    position = torch.arange(TOKENS, device=DEVICE, dtype=torch.float32)
    freqs = model.EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])(position[None, :, None].expand(batch, -1, 3))
    return x, vec, freqs


def run(block, inputs, monkeypatch, fused, split=None, options=None):
    monkeypatch.setattr(model, "_FUSED_INT8", fused)
    x, vec, freqs = inputs
    before = x.clone()
    out = block(x, vec, freqs, timestep_zero_index=split, transformer_options=options if options is not None else {})
    assert torch.equal(x, before)
    return out


def relative_error(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


@requires_prepared_rows
@pytest.mark.parametrize("split", [None, 17])
@torch.inference_mode()
def test_fused_block_is_as_accurate_as_standard(split, monkeypatch):
    block, inputs = make_block(), make_inputs(1, split)
    routes = [run(block, inputs, monkeypatch, fused, split) for fused in (False, True)]
    for name in LINEARS:
        linear = block.get_submodule(name)
        linear.weight = torch.nn.Parameter(linear.weight.to(torch.float32), requires_grad=False)
    reference = run(block, (inputs[0].float(), inputs[1].float(), inputs[2]), monkeypatch, False, split)
    standard, fused = (relative_error(out, reference) for out in routes)
    assert fused < 1.05 * standard < 1e-2


class Rows:
    """Counts projections per route."""

    def __init__(self, monkeypatch, block):
        self.names = {id(block.get_submodule(n)): n for n in LINEARS}
        self.fused, self.standard = [], []
        project = ops.LinearInput.linear

        def linear(source, module, *args, **kwargs):
            name = self.names[id(module)]
            seen = []
            materialize = source._float is None
            with patch.object(type(module), "__call__", autospec=True,
                              side_effect=lambda m, *a, **k: (seen.append(m), torch.nn.Module.__call__(m, *a, **k))[1]):
                out = project(source, module, *args, **kwargs)
            (self.standard if seen else self.fused).append(name)
            assert seen or materialize or source._float is not None
            return out

        monkeypatch.setattr(ops.LinearInput, "linear", linear)


@requires_prepared_rows
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("split", [None, 17])
@torch.inference_mode()
def test_fused_block_matches_standard(batch, split, monkeypatch):
    block, inputs = make_block(), make_inputs(batch, split)
    expected = run(block, inputs, monkeypatch, False, split)
    rows = Rows(monkeypatch, block)
    actual = run(block, inputs, monkeypatch, True, split)
    assert sorted(rows.fused) == sorted(LINEARS) and not rows.standard
    assert actual.dtype == DTYPE and relative_error(actual, expected) < TOLERANCE


@requires_prepared_rows
@pytest.mark.parametrize("name", LINEARS)
@pytest.mark.parametrize("kind", ["bypass", "weight_function", "hook"])
@pytest.mark.parametrize("split", [None, 17])
@torch.inference_mode()
def test_adapter_on_one_projection_is_applied(name, kind, split, monkeypatch):
    block, inputs = make_block(), make_inputs(2, split)
    linear = block.get_submodule(name)
    plain = run(block, inputs, monkeypatch, True, split)
    down = torch.randn(4, linear.in_features, dtype=DTYPE, device=DEVICE) / linear.in_features ** 0.5
    up = torch.randn(linear.out_features, 4, dtype=DTYPE, device=DEVICE)
    delta = lambda x: x @ down.T @ up.T  # noqa: E731
    with ExitStack() as stack:
        if kind == "bypass":
            hook = BypassForwardHook(linear, LoRAAdapter(set(), (up, down, None, None, None, None)))
            hook.inject()
            stack.callback(hook.eject)
        elif kind == "weight_function":
            linear.weight_function = [lambda w: w + up @ down]
        else:
            stack.callback(linear.register_forward_hook(lambda m, a, out: out + delta(a[0])).remove)
        expected = run(block, inputs, monkeypatch, False, split)
        rows = Rows(monkeypatch, block)
        actual = run(block, inputs, monkeypatch, True, split)
    assert rows.standard == [name]
    assert sorted(rows.fused) == sorted(set(LINEARS) - {name})
    assert relative_error(actual, expected) < TOLERANCE
    assert relative_error(plain, expected) > 5e-2


@requires_prepared_rows
@torch.inference_mode()
def test_ejected_adapter_restores_the_fused_route(monkeypatch):
    block, inputs = make_block(), make_inputs()
    plain = run(block, inputs, monkeypatch, True)
    linear = block.attn.wv
    original = linear.forward
    linear.forward = lambda x: original(x) * 2
    assert not torch.equal(run(block, inputs, monkeypatch, True), plain)
    linear.forward = original
    rows = Rows(monkeypatch, block)
    assert torch.equal(run(block, inputs, monkeypatch, True), plain)
    assert not rows.standard


@requires_prepared_rows
@torch.inference_mode()
def test_patched_weight_from_the_cast_is_used(monkeypatch):
    """A low-VRAM patch reaches the projection as a requantized weight."""
    block, inputs = make_block(), make_inputs()
    linear = block.mlp.up
    delta = torch.randn(linear.weight.shape, dtype=DTYPE, device=DEVICE) / linear.in_features ** 0.5
    patched = linear.weight.requantize_from_float(linear.weight.dequantize() + delta, scale="recalculate")
    context = ops.CastBiasWeightContext
    casts = []

    class Cast(context):
        def __enter__(self):
            casts.append(True)
            weight, bias = super().__enter__()
            assert casts.count(True) - casts.count(False) == 1
            return (patched if weight is linear.weight or weight is linear.weight.data else weight), bias

        def __exit__(self, *exc):
            casts.append(False)
            return super().__exit__(*exc)

    plain = run(block, inputs, monkeypatch, True)
    with patch.object(ops, "CastBiasWeightContext", Cast):
        actual = run(block, inputs, monkeypatch, True)
    assert casts == [True, False] * len(LINEARS)
    linear.weight = torch.nn.Parameter(patched, requires_grad=False)
    expected = run(block, inputs, monkeypatch, True)
    assert torch.equal(actual, expected) and relative_error(plain, expected) > 5e-2


@requires_prepared_rows
@torch.inference_mode()
def test_attention_patches_keep_their_contract(monkeypatch):
    block, inputs = make_block(), make_inputs(2)
    calls = []

    def attn1(q, k, v, pe, attn_mask, extra_options):
        calls.append(("attn1", q.clone(), k.clone(), pe, extra_options["block_index"]))
        return {"q": q * 0.5, "k": k, "v": v + 0.1}

    def output(out, extra_options):
        calls.append(("output", out.clone(), extra_options["block_index"]))
        return out * 0.7

    options = {"block_index": 3, "patches": {"attn1_patch": [attn1], "attn1_output_patch": [output]}}
    expected = run(block, inputs, monkeypatch, False, options=options)
    standard, calls[:] = list(calls), []
    rows = Rows(monkeypatch, block)
    actual = run(block, inputs, monkeypatch, True, options=options)
    assert sorted(rows.fused) == sorted(LINEARS)
    assert relative_error(actual, expected) < TOLERANCE
    assert [c[0] for c in calls] == [c[0] for c in standard] == ["attn1", "output"]
    for a, b in zip(calls, standard):
        assert a[-1] == 3 and relative_error(a[1], b[1]) < TOLERANCE
    assert calls[0][3] is inputs[2]
    assert not torch.equal(actual, run(block, inputs, monkeypatch, True))


@requires_prepared_rows
@pytest.mark.parametrize("target", ["attn", "mlp", "prenorm"])
@torch.inference_mode()
def test_replaced_submodules_run(target, monkeypatch):
    block, inputs = make_block(), make_inputs()
    module = getattr(block, target)
    forward = module.forward
    seen = []

    def replacement(x, *args, **kwargs):
        assert type(x) is torch.Tensor
        seen.append(target)
        return forward(x, *args, **kwargs) * 0.5

    module.forward = replacement
    expected = run(block, inputs, monkeypatch, False)
    actual = run(block, inputs, monkeypatch, True)
    assert seen == [target] * 2 and relative_error(actual, expected) < TOLERANCE


@pytest.mark.parametrize("reason", ["kitchen", "float_weights", "training"])
def test_standard_route_is_unchanged(reason, monkeypatch):
    block, inputs = make_block(), make_inputs(2, 17)
    if reason == "kitchen":
        monkeypatch.setattr(LAYOUT, "prepare_rms_adaln_input", classmethod(lambda *a, **k: NotImplemented), raising=False)
    elif reason == "float_weights":
        for name in LINEARS:
            linear = block.get_submodule(name)
            linear.weight = torch.nn.Parameter(linear.weight.dequantize(), requires_grad=False)
            linear.layout_type = linear.quant_format = None
    else:
        monkeypatch.setattr(ops.comfy.model_management, "in_training", True)
    with torch.inference_mode(reason != "training"):
        if reason == "training":
            inputs[0].requires_grad_()
        expected = run(block, inputs, monkeypatch, False, 17)
        actual = run(block, inputs, monkeypatch, True, 17)
        assert torch.equal(actual, expected)
        if reason == "training":
            actual.sum().backward()
            assert inputs[0].grad is not None and inputs[0].grad.abs().sum() > 0


@requires_prepared_rows
@torch.inference_mode()
def test_forced_casts(monkeypatch):
    block, inputs = make_block(), make_inputs()
    plain = run(block, inputs, monkeypatch, True)
    for name in LINEARS:
        block.get_submodule(name).comfy_force_cast_weights = True
    rows = Rows(monkeypatch, block)
    assert torch.equal(run(block, inputs, monkeypatch, True), plain) and not rows.standard
    # In another dtype the module multiplies by the dequantized weight.
    assert not ops.LinearInput.accepts(block.mlp.down, torch.float16)


@requires_prepared_rows
@pytest.mark.parametrize("references", [False, True])
@torch.inference_mode()
def test_denoiser(references, monkeypatch):
    torch.manual_seed(0)
    dit = model.SingleStreamDiT(features=1024, tdim=64, txtdim=256, heads=8, kvheads=2, layers=2, txtlayers=2,
                                txtheads=2, txtkvheads=2, dtype=DTYPE, device="cpu", operations=ops.manual_cast)
    sd = {name: torch.randn_like(p, dtype=DTYPE) * (0.2 if p.ndim == 1 else p.shape[-1] ** -0.5)
          for name, p in dit.named_parameters()}
    dit.load_state_dict(sd, strict=False, assign=True)
    for i in range(2):
        dit.blocks[i] = make_block()
    dit.to(DEVICE)
    x = torch.randn(2, 16, 8, 8, dtype=DTYPE, device=DEVICE)
    context = torch.randn(2, 5, 512, dtype=DTYPE, device=DEVICE)
    kwargs = {"ref_latents": [x[:, :, :6].clone()], "ref_latents_method": "index_timestep_zero"} if references else {}
    out = []
    rows = Rows(monkeypatch, dit.blocks[0])
    rows.names.update({id(dit.blocks[1].get_submodule(n)): n for n in LINEARS})
    for fused in (False, True):
        monkeypatch.setattr(model, "_FUSED_INT8", fused)
        out.append(dit(x, torch.tensor([0.7, 0.7], device=DEVICE), context, **kwargs))
        assert len(rows.fused) == (2 * len(LINEARS) if fused else 0) and not rows.standard
    assert relative_error(out[1], out[0]) < 2 * TOLERANCE
