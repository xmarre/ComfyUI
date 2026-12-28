"""Measurement nodes for the inference benchmark harness.

PerfProbe wraps the sampler and the diffusion model without adding transformer
patches or attention overrides, so model code that keys fast paths on those
options behaves as it does without the probe.

Results are written to the directory named by PERF_PROBE_DIR.
"""

import json
import os
import time

import torch

import comfy.ldm.modules.attention
import comfy.model_management
import comfy.patcher_extension

_KEY = "perf_probe"


def _tensors(value):
    if getattr(value, "is_nested", False):
        return list(value.unbind())
    return [value]


class _Probe:
    def __init__(self, label, save_latent, profile_call):
        self.label = label
        self.save_latent = save_latent
        self.profile_call = profile_call
        self.calls = []

    def _mark(self):
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def diffusion_model(self, executor, *args, **kwargs):
        index = len(self.calls)
        profiler = None
        if index == self.profile_call:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if self.cuda:
                torch.cuda.synchronize()
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            profiler = torch.profiler.profile(activities=activities, record_shapes=True)
            profiler.__enter__()
        host_start = time.perf_counter()
        start = self._mark()
        try:
            output = executor(*args, **kwargs)
            end = self._mark()
            host_end = time.perf_counter()
            self.calls.append({"start": start, "end": end, "host_s": host_end - host_start,
                               "input_shapes": [list(t.shape) for t in _tensors(args[0])]
                               if isinstance(args[0], torch.Tensor) or getattr(args[0], "is_nested", False)
                               else [list(t.shape) for t in args[0]]})
        finally:
            if profiler is not None:
                if self.cuda:
                    torch.cuda.synchronize()
                profiler.__exit__(None, None, None)
                self._export(profiler, index)
        return output

    def _export(self, profiler, index):
        base = os.path.join(self.directory, "{}-call{}".format(self.label, index))
        profiler.export_chrome_trace(base + ".trace.json.gz")
        rows = []
        for item in profiler.key_averages():
            rows.append({"name": item.key, "count": item.count,
                         "self_device_us": item.self_device_time_total,
                         "self_cpu_us": item.self_cpu_time_total})
        rows.sort(key=lambda row: -row["self_device_us"])
        with open(base + ".ops.json", "w") as handle:
            json.dump(rows, handle, indent=1)

    def outer_sample(self, executor, *args, **kwargs):
        self.directory = os.environ["PERF_PROBE_DIR"]
        self.cuda = comfy.model_management.get_torch_device().type == "cuda"
        self.calls = []
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start, first = time.perf_counter(), self._mark()
        output = executor(*args, **kwargs)
        last = self._mark()
        if self.cuda:
            torch.cuda.synchronize()
        wall = time.perf_counter() - start

        calls = []
        for index, call in enumerate(self.calls):
            row = {"host_s": call["host_s"], "input_shapes": call["input_shapes"], "profiled": index == self.profile_call}
            if self.cuda:
                row["device_s"] = call["start"].elapsed_time(call["end"]) / 1000
                if index:
                    row["gap_before_s"] = self.calls[index - 1]["end"].elapsed_time(call["start"]) / 1000
            else:
                row["device_s"] = call["end"] - call["start"]
            calls.append(row)
        record = {"label": self.label, "sample_wall_s": wall, "calls": calls, "time_unix": time.time()}
        if self.cuda:
            record["sample_device_s"] = first.elapsed_time(last) / 1000
            record["torch_peak_allocated"] = torch.cuda.max_memory_allocated()
            record["torch_peak_reserved"] = torch.cuda.max_memory_reserved()
        self.calls = []
        path = os.path.join(self.directory, self.label)
        if self.save_latent:
            torch.save([t.detach().cpu() for t in _tensors(output)], path + ".latent.pt")
        with open(path + ".probe.json", "w") as handle:
            json.dump(record, handle, indent=1)
        return output


class PerfProbe:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "label": ("STRING", {"default": "run"}),
            "save_latent": ("BOOLEAN", {"default": True}),
            "profile_call": ("INT", {"default": -1, "min": -1, "max": 10000}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "_for_testing"

    def apply(self, model, label, save_latent, profile_call):
        if os.path.basename(label) != label:
            raise ValueError("PerfProbe label must be a plain file name")
        types = comfy.patcher_extension.WrappersMP
        probe = _Probe(label, save_latent, profile_call)
        model = model.clone()
        model.remove_wrappers_with_key(types.OUTER_SAMPLE, _KEY)
        model.remove_wrappers_with_key(types.DIFFUSION_MODEL, _KEY)
        model.add_wrapper_with_key(types.OUTER_SAMPLE, _KEY, probe.outer_sample)
        model.add_wrapper_with_key(types.DIFFUSION_MODEL, _KEY, probe.diffusion_model)
        return (model,)


class PerfAttentionSchedule:
    """Uses the default attention for the first sampling steps and INT8 attention for the others."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "exact_steps": ("INT", {"default": 3, "min": 0, "max": 10000}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "_for_testing"

    def apply(self, model, exact_steps):
        name = "optimized_attention_override"
        if name in model.model_options["transformer_options"]:
            raise ValueError("PerfAttentionSchedule needs a model without an attention override")
        source = model.clone()
        source.set_model_optimized_attention(comfy.ldm.modules.attention.get_attention_function("comfy_kitchen_int8"))
        override = source.model_options["transformer_options"][name]

        def wrapper(executor, *args, **kwargs):
            def schedule(value):
                if not isinstance(value, dict) or "sample_sigmas" not in value:
                    return value
                # The step is the last schedule entry that is not below the current sigma.
                step = int((value["sample_sigmas"] >= value["sigmas"][0] * (1 - 1e-5)).sum()) - 1
                return value if step < exact_steps else {**value, name: override}

            return executor(*map(schedule, args), **{key: schedule(value) for key, value in kwargs.items()})

        model = model.clone()
        model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "perf_attention_schedule", wrapper)
        return (model,)


NODE_CLASS_MAPPINGS = {"PerfProbe": PerfProbe, "PerfAttentionSchedule": PerfAttentionSchedule}
