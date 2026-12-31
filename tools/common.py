"""Shared by the gate tools: the pictures, the processor, file hashes, the CPU environment record."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import subprocess

import torch

PICTURES = {
    # id: (file, prompt, centre crop box or None, private_picture)
    "P1": ("P1_Peak_District_Sheep_field_2.JPG", "a sheep.", None, False),
    "P2": ("P2_Track_behind_parked_cars_west_of_zebra.jpg", "a car. a bicycle.", None, True),
    "P3": ("P3_shaved_cat.jpg", "a cat. a sofa.", (212, 0, 2747, 1901), False),
}
INPUT_KEYS = ("pixel_values", "input_ids", "token_type_ids", "attention_mask")
ENV = {"MKL_CBWR": "AVX2,STRICT", "ATEN_CPU_CAPABILITY": "avx2", "ONEDNN_MAX_CPU_ISA": "AVX2"}
THREADS = 4


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def processor(weights):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(weights, local_files_only=True)


def make_inputs(proc, folder, pic):
    from PIL import Image, ImageOps

    name, prompt, crop, _ = PICTURES[pic]
    image = ImageOps.exif_transpose(Image.open(os.path.join(folder, name))).convert("RGB")
    if crop:
        image = image.crop(crop)
    out = proc(images=image, text=prompt, size={"height": 480, "width": 640}, return_tensors="pt")
    assert out["pixel_values"].shape == (1, 3, 480, 640) and bool(out["pixel_mask"].all())
    return {k: out[k].contiguous() for k in INPUT_KEYS}, image.size


def environment():
    torch.set_num_threads(THREADS)
    wrong = {k: os.environ.get(k) for k, v in ENV.items() if os.environ.get(k) != v}
    assert not wrong and torch.backends.cpu.get_cpu_capability() == "AVX2", f"environment not canonical: {wrong}"
    cpu = next(x.split(":", 1)[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name"))
    import transformers

    return {"host": "the test PC", "cpu": cpu, "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "threads": torch.get_num_threads(), "env": ENV}


def device_environment():
    """What the device step runs on: the ttnn version and the commit of the tt-metal checkout at TT_METAL_HOME."""
    head = subprocess.check_output(["git", "-C", os.environ["TT_METAL_HOME"], "rev-parse", "HEAD"], text=True)
    return {"ttnn": importlib.metadata.version("ttnn"), "tt_metal_commit": head.strip()}


def files_of(folder):
    return {n: {"sha256": sha256(os.path.join(folder, n)), "bytes": os.path.getsize(os.path.join(folder, n))}
            for n in sorted(os.listdir(folder)) if n.endswith(".safetensors")}
