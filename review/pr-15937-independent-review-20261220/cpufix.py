"""pytest plugin: force ComfyUI CPU mode before test modules import comfy.stack."""
from comfy.cli_args import args

args.cpu = True
