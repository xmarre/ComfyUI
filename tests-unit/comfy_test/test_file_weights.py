import copy
import json
import os
import shutil

import pytest
import safetensors.torch
import torch

import comfy.cli_args

if not torch.cuda.is_available():
    comfy.cli_args.args.cpu = True

import comfy.file_weights as file_weights
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
from comfy.quant_ops import QuantizedTensor

FEATURES = 256
LAYERS = 3
CPU = torch.device("cpu")
# The meta device stands in for a GPU: tensors on it occupy no RAM and cannot be copied back.
GPU = torch.device("meta")


class Model(torch.nn.Module):
    def __init__(self, ops, dtype=None):
        super().__init__()
        self.layers = torch.nn.ModuleList([ops.Linear(FEATURES, FEATURES, bias=False, dtype=dtype) for _ in range(LAYERS)])
        self.device = CPU
        self.model_lowvram = False
        self.lowvram_patch_counter = 0
        self.model_loaded_weight_memory = 0
        self.model_offload_buffer_memory = 0
        self.current_weight_patches_uuid = None


def checkpoint(path, quantized):
    conf = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)
    sd = {}
    for i in range(LAYERS):
        if quantized:
            sd[f"layers.{i}.weight"] = torch.randint(-127, 128, (FEATURES, FEATURES), dtype=torch.int8)
            sd[f"layers.{i}.weight_scale"] = torch.rand(FEATURES, 1) * 0.01 + 0.001
            sd[f"layers.{i}.comfy_quant"] = conf.clone()
        else:
            sd[f"layers.{i}.weight"] = torch.randn(FEATURES, FEATURES)
    safetensors.torch.save_file(sd, path)
    return sd


@pytest.fixture(autouse=True)
def static_loading(monkeypatch):
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)
    monkeypatch.setattr(comfy.utils, "DISABLE_MMAP", False)
    # the loader replaces meta parameters, which usually are weights missing from a checkpoint
    monkeypatch.setattr(comfy.ops.disable_weight_init, "_zero_init_parameter", lambda module, name: None)


@pytest.fixture(params=[False, True], ids=["plain", "int8"])
def quantized(request):
    return request.param


@pytest.fixture
def loaded(tmp_path, quantized):
    path = str(tmp_path / "model.safetensors")
    reference = checkpoint(path, quantized)
    with torch.inference_mode():
        sd = comfy.utils.load_torch_file(path)
        if quantized:
            model = Model(comfy.ops.mixed_precision_ops({}, torch.float32))
            model.load_state_dict(sd, strict=False)
        else:
            model = Model(comfy.ops.disable_weight_init)
            model.load_state_dict(sd, assign=True)
    return model.requires_grad_(False), reference, path


def data(param):
    return param._qdata if isinstance(param, QuantizedTensor) else param


def assert_from_file(model, reference):
    for i, layer in enumerate(model.layers):
        assert file_weights.is_file_backed(layer.weight)
        assert torch.equal(data(layer.weight), reference[f"layers.{i}.weight"])
        if isinstance(layer.weight, QuantizedTensor):
            assert torch.equal(layer.weight._params.scale, reference[f"layers.{i}.weight_scale"])


def load(patcher):
    with torch.inference_mode():
        patcher.partially_load(patcher.load_device, 1e32)


def add_patch(patcher, layers=(1,)):
    patches = {f"layers.{i}.weight": ("diff", (torch.full((FEATURES, FEATURES), 0.5),)) for i in layers}
    assert set(patcher.add_patches(patches, 1.0)) == set(patches)


def test_loader_marks_mapped_tensors_only(tmp_path, monkeypatch):
    path = str(tmp_path / "model.safetensors")
    checkpoint(path, False)
    assert all(map(file_weights.is_file_backed, comfy.utils.load_torch_file(path).values()))
    monkeypatch.setattr(comfy.utils, "DISABLE_MMAP", True)
    assert not any(map(file_weights.is_file_backed, comfy.utils.load_torch_file(path).values()))


@pytest.mark.parametrize("inference_unload", [False, True])
def test_unload_returns_to_the_file(loaded, inference_unload):
    model, reference, _ = loaded
    patcher = comfy.model_patcher.ModelPatcher(model, GPU, CPU)
    for _ in range(2):
        load(patcher)
        assert all(layer.weight.device == GPU for layer in model.layers)
        # leaving the meta device by a copy would raise, so only the file can provide the data
        with torch.inference_mode(inference_unload):
            patcher.detach()
        assert_from_file(model, reference)
        assert model.device == CPU and patcher.loaded_size() == 0


def test_partial_unload_returns_to_the_file(loaded):
    model, reference, _ = loaded
    patcher = comfy.model_patcher.ModelPatcher(model, GPU, CPU)
    load(patcher)
    full = patcher.loaded_size()
    with torch.inference_mode():
        freed = patcher.partially_unload(CPU, 1)
    offloaded = [layer for layer in model.layers if layer.weight.device == CPU]
    assert freed > 0 and 0 < len(offloaded) < LAYERS
    assert patcher.loaded_size() == full - freed
    assert all(file_weights.is_file_backed(layer.weight) for layer in offloaded)
    load(patcher)
    assert all(layer.weight.device == GPU for layer in model.layers)


def test_replaced_weight_is_not_restored(loaded):
    model, _, _ = loaded
    model.to(GPU)
    layer = model.layers[0]
    layer.weight = torch.nn.Parameter(torch.zeros(FEATURES, FEATURES, device=GPU), requires_grad=False)
    assert file_weights.source(layer, "weight") is None


def move(module, device=GPU):
    file_weights.move_module(module, device)


def test_modified_weight_is_not_restored(loaded):
    model, _, _ = loaded
    for layer in model.layers:
        move(layer)
    assert all(file_weights.source(layer, "weight") is not None for layer in model.layers)
    data(model.layers[0].weight).zero_()
    replaced = model.layers[1]
    replaced.weight = torch.nn.Parameter(torch.zeros(FEATURES, FEATURES, device=GPU), requires_grad=False)
    assert file_weights.source(model.layers[0], "weight") is None
    assert file_weights.source(replaced, "weight") is None
    assert file_weights.source(model.layers[2], "weight") is not None


def test_overwritten_file_is_not_used(loaded):
    model, _, path = loaded
    for layer in model.layers:
        move(layer)
    shutil.copy(path, path + ".new")
    os.replace(path + ".new", path)
    assert all(file_weights.source(layer, "weight") is None for layer in model.layers)


def test_copied_module_has_no_sources(loaded):
    model, _, _ = loaded
    move(model.layers[0])
    clone = copy.deepcopy(model.layers[0])
    assert file_weights.source(clone, "weight") is None
    assert file_weights.source(model.layers[0], "weight") is not None


@pytest.mark.parametrize("offload", [CPU, GPU], ids=["offload_cpu", "offload_gpu"])
def test_patched_weight_keeps_no_backup_copy(loaded, monkeypatch, offload):
    model, reference, _ = loaded
    patcher = comfy.model_patcher.ModelPatcher(model, GPU, offload)
    add_patch(patcher)
    monkeypatch.setattr(comfy.lora, "calculate_weight", lambda patches, weight, key, **kwargs: weight.dequantize() if isinstance(weight, QuantizedTensor) else weight)
    monkeypatch.setattr(comfy.float, "stochastic_rounding", lambda value, dtype, seed=0: value.to(dtype))
    monkeypatch.setattr(comfy.model_patcher, "get_key_weight", lambda model, key, get=comfy.model_patcher.get_key_weight: (get(model, key)[0], None, None))

    for _ in range(2):
        load(patcher)
        backup, = patcher.backup.values()
        assert file_weights.is_file_backed(backup.weight)
        assert torch.equal(data(backup.weight), reference["layers.1.weight"])
        assert all(layer.weight.device == GPU for layer in model.layers)

        # another set of patches unpatches and loads again
        patcher.patches_uuid = object()
        load(patcher)
        backup, = patcher.backup.values()
        assert file_weights.is_file_backed(backup.weight)

        patcher.detach()
        assert_from_file(model, reference)


def test_patched_weights_match_a_copied_backup(loaded, monkeypatch):
    """Real arithmetic: patched and restored values equal those of a model without file-backed weights."""
    model, reference, path = loaded
    values = []
    for backed in (True, False):
        if not backed:
            monkeypatch.setattr(file_weights, "is_file_backed", lambda tensor: False)
        patcher = comfy.model_patcher.ModelPatcher(model, CPU, CPU)
        add_patch(patcher, layers=(0, 2))
        load(patcher)
        values.append([data(layer.weight).clone() for layer in model.layers])
        patcher.detach()
        for i, layer in enumerate(model.layers):
            assert torch.equal(data(layer.weight), reference[f"layers.{i}.weight"])
    assert all(torch.equal(a, b) for a, b in zip(*values))
    assert not torch.equal(values[0][0], reference["layers.0.weight"])
    # the file itself is never written
    assert torch.equal(safetensors.torch.load_file(path)["layers.0.weight"], reference["layers.0.weight"])


@pytest.mark.parametrize("quantized", [False], indirect=True)
def test_inplace_patching_copies_the_backup(loaded):
    model, _, _ = loaded
    patcher = comfy.model_patcher.ModelPatcher(model, CPU, CPU, weight_inplace_update=True)
    key = "layers.1.weight"
    weight = model.layers[1].weight
    assert data(patcher._backup_weight(key, weight, True)).data_ptr() != data(weight).data_ptr()
    assert data(patcher._backup_weight(key, weight, False)).data_ptr() == data(weight).data_ptr()


def test_readahead_bounds_the_window(tmp_path, monkeypatch):
    path = str(tmp_path / "model.safetensors")
    size = 2 * file_weights.Readahead.MIN_SIZE
    reference = {str(i): torch.randint(0, 255, (size,), dtype=torch.uint8) for i in range(8)}
    safetensors.torch.save_file(reference, path)
    tensors = [comfy.utils.load_torch_file(path)[str(i)] for i in range(8)]
    monkeypatch.setattr(file_weights.Readahead, "WINDOW", 2 * size)
    monkeypatch.setattr(file_weights.Readahead, "CHUNK", size // 2)
    with file_weights.Readahead(tensors + [torch.zeros(size)]) as readahead:
        for i in (0, 1, 2, 5, 3, 4, 6, 7):
            readahead.wait(tensors[i])
            assert readahead._ahead <= 4 * size
            assert torch.equal(tensors[i], reference[str(i)])
        readahead.wait(tensors[0])
        readahead.wait(torch.zeros(size))
    assert readahead._ahead == 0


def test_readahead_can_be_abandoned(tmp_path):
    path = str(tmp_path / "model.safetensors")
    checkpoint(path, False)
    tensors = list(comfy.utils.load_torch_file(path).values())
    with pytest.raises(comfy.model_management.InterruptProcessingException):
        with file_weights.Readahead(tensors) as readahead:
            readahead.wait(tensors[0])
            raise comfy.model_management.InterruptProcessingException()
