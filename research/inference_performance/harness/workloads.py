"""API-format prompts for the benchmark workloads."""

KREA2_PROMPT = ("A photograph of a brass microscope on a wooden desk beside a window, soft afternoon light, "
                "a blue ceramic cup, engraved metal, fine wood grain, natural color reproduction.")
H3_PROMPT = ("A potter shapes a tall clay vase on a spinning wheel in a sunlit workshop. The camera moves slowly "
             "to the right. The wheel hums and water drips into a metal bowl.")


def _link(node, slot=0):
    return [str(node), slot]


def _model_chain(graph, model, cfg, label, profile_call):
    if cfg.get("compute_dtype"):
        graph["dtype"] = {"class_type": "ModelComputeDtype", "inputs": {"model": model, "dtype": cfg["compute_dtype"]}}
        model = _link("dtype")
    if cfg.get("attention"):
        graph["attention"] = {"class_type": "ModelAttentionBackend",
                              "inputs": {"model": model, "attention": cfg["attention"]}}
        model = _link("attention")
    if cfg.get("exact_steps") is not None:
        graph["schedule"] = {"class_type": "PerfAttentionSchedule",
                             "inputs": {"model": model, "exact_steps": cfg["exact_steps"]}}
        model = _link("schedule")
    graph["probe"] = {"class_type": "PerfProbe", "inputs": {
        "model": model, "label": label, "save_latent": True, "profile_call": profile_call}}
    return _link("probe")


def krea2(cfg, seed, label, profile_call=-1):
    graph = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": cfg["unet"], "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": cfg["clip"], "type": "krea2", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": cfg["vae"]}},
        "positive": {"class_type": "CLIPTextEncode", "inputs": {"clip": _link("clip"), "text": cfg.get("prompt", KREA2_PROMPT)}},
        "negative": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": _link("positive")}},
        "latent": {"class_type": "EmptySD3LatentImage",
                   "inputs": {"width": cfg["width"], "height": cfg["height"], "batch_size": 1}},
    }
    model = _model_chain(graph, _link("unet"), cfg, label, profile_call)
    graph["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": model, "seed": seed, "steps": cfg["steps"], "cfg": cfg.get("cfg", 1.0), "sampler_name": "euler",
        "scheduler": "simple", "positive": _link("positive"), "negative": _link("negative"),
        "latent_image": _link("latent"), "denoise": 1.0}}
    graph["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": _link("sampler"), "vae": _link("vae")}}
    graph["save"] = {"class_type": "SaveImage", "inputs": {"images": _link("decode"), "filename_prefix": label}}
    return graph


def h3(cfg, seed, label, profile_call=-1):
    graph = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": cfg["unet"], "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": cfg["clip"], "type": "minimax", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": cfg["vae"]}},
        "audio_vae": {"class_type": "VAELoader", "inputs": {"vae_name": cfg["audio_vae"]}},
        "cond": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": _link("clip"), "vae": _link("vae"), "prompt": cfg.get("prompt", H3_PROMPT),
            "width": cfg["width"], "height": cfg["height"], "length": cfg["length"]}},
        "negative": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": _link("cond")}},
    }
    if cfg.get("reference_image"):
        graph["reference"] = {"class_type": "LoadImage", "inputs": {"image": cfg["reference_image"]}}
        node = graph["cond"]
        node["class_type"] = "MiniMaxH3ReferenceToVideo"
        node["inputs"].update({"audio_vae": _link("audio_vae"), "ref_image_size": "match",
                               "ref_images.ref_image_0": _link("reference")})
    model = _model_chain(graph, _link("unet"), cfg, label, profile_call)
    graph["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": model, "seed": seed, "steps": cfg["steps"], "cfg": cfg.get("cfg", 1.0), "sampler_name": "euler",
        "scheduler": "simple", "positive": _link("cond"), "negative": _link("negative"),
        "latent_image": _link("cond", 1), "denoise": 1.0}}
    graph["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": _link("sampler"), "vae": _link("vae")}}
    graph["decode_audio"] = {"class_type": "VAEDecodeAudio",
                             "inputs": {"samples": _link("sampler"), "vae": _link("audio_vae")}}
    graph["video"] = {"class_type": "CreateVideo", "inputs": {
        "images": _link("decode"), "audio": _link("decode_audio"), "fps": 24.0}}
    graph["save"] = {"class_type": "SaveVideo", "inputs": {
        "video": _link("video"), "filename_prefix": label, "format": "mp4", "format.codec": "auto"}}
    return graph


def smoke(cfg, seed, label, profile_call=-1):
    """Exercises the runner without a checkpoint."""
    return {
        "image": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": seed % 0xFFFFFF}},
        "save": {"class_type": "SaveImage", "inputs": {"images": _link("image"), "filename_prefix": label}},
    }


FAMILIES = {"krea2": krea2, "h3": h3, "smoke": smoke}
