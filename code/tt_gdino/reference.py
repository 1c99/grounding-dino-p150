# ----- begin licence header (added in the public copy) -----
# Derived from Hugging Face transformers v5.12.1,
#   src/transformers/models/grounding_dino/modeling_grounding_dino.py
# Copyright 2024 IDEA Research and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.
# ----- end licence header -----
"""The CPU side: transformers' model (random or pinned weights), its taps, and random-weight helpers."""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
from transformers import GroundingDinoConfig, GroundingDinoForObjectDetection

HEIGHT, WIDTH = 480, 640


def config_from(weights_dir):
    return GroundingDinoConfig.from_json_file(f"{weights_dir}/config.json")


def randomize(module, seed):
    """Seeded values that make every weight matter (the initial values are tiny or zero in several places)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            noise = torch.randn(p.shape, generator=g)
            if "norm" in name.lower() and name.endswith("weight"):
                p.copy_(1 + 0.1 * noise)
            elif p.dim() > 1:
                p.copy_(noise * (0.6 / max(1, p[0].numel()) ** 0.5))
            else:
                p.copy_(0.1 * noise)
        for name, p in module.named_parameters():
            if name.endswith(("vision_param", "text_param")):
                p.fill_(0.3)
    return module


def random_model(config, seed=20261231):
    torch.manual_seed(seed)
    model = GroundingDinoForObjectDetection(config).eval()
    return randomize(model, seed)


def load_model(weights_dir):
    return GroundingDinoForObjectDetection.from_pretrained(
        weights_dir, use_safetensors=True, local_files_only=True
    ).eval()


def random_inputs(seed=1, height=HEIGHT, width=WIDTH):
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor([[101, 1037, 8351, 1012, 1037, 2482, 1012, 102]])
    return {
        "pixel_values": torch.randn(1, 3, height, width, generator=g),
        "input_ids": ids,
        "token_type_ids": torch.zeros_like(ids),
        "attention_mask": torch.ones_like(ids),
    }


@contextlib.contextmanager
def forced_selection(idx):
    """The model's own top-900 choice returns idx (1,900) instead. Yields a list with one entry per replaced call."""
    real, used = torch.topk, []

    def topk(x, k, *args, **kwargs):
        if x.dim() == 2 and k == idx.shape[1] and x.shape[1] > k:
            used.append(k)
            return x.gather(1, idx), idx
        return real(x, k, *args, **kwargs)

    torch.topk = topk
    try:
        yield used
    finally:
        torch.topk = real


@torch.no_grad()
def forward(model, inputs, forced_idx=None):
    """One CPU forward with the gate's taps. forced_idx: the 900 proposals to decode instead of the model's own."""
    taps = {}
    m = model.model
    hooks = []

    def enc_pre(_, args, kwargs):
        taps["vision_in"] = kwargs["vision_features"].detach().clone()
        taps["text_in"] = kwargs["text_features"].detach().clone()

    hooks.append(m.encoder.register_forward_pre_hook(enc_pre, with_kwargs=True))
    hooks.append(
        m.backbone.conv_encoder.model.register_forward_hook(
            lambda _, __, out: taps.update({f"swin_stage{i + 2}": f.detach() for i, f in enumerate(out.feature_maps)})
        )
    )
    forced = contextlib.nullcontext([]) if forced_idx is None else forced_selection(forced_idx)
    try:
        with forced as used:
            out = model(**inputs)
        assert forced_idx is None or len(used) == 1, "the selection was not replaced"
    finally:
        for h in hooks:
            h.remove()
    taps["enc_vision"] = out.encoder_last_hidden_state_vision
    taps["enc_text"] = out.encoder_last_hidden_state_text
    taps["enc_score"] = out.enc_outputs_class.max(-1)[0]
    own = torch.topk(taps["enc_score"], m.config.num_queries, dim=1)[1]
    taps["topk"] = own if forced_idx is None else forced_idx
    mask = inputs["attention_mask"].bool()
    for i in range(m.config.decoder_layers):
        h = out.intermediate_hidden_states[:, i]
        taps[f"dec_hidden_{i + 1}"] = h
        taps[f"dec_logits_{i + 1}"] = model.class_embed[i](h, taps["enc_text"], mask)
    taps["logits"] = out.logits
    taps["pred_boxes"] = out.pred_boxes
    return taps


@contextlib.contextmanager
def fp32_grid_sample():
    """torch refuses a bfloat16 image with a float32 grid, which the bfloat16 model produces (its reference points are
    float32). Both operands go to float32, the op runs in float32, and the result is rounded to the image's type once."""
    real = F.grid_sample

    def sample(image, grid, *args, **kwargs):
        return real(image.float(), grid.float(), *args, **kwargs).to(image.dtype)

    F.grid_sample = sample
    try:
        yield
    finally:
        F.grid_sample = real


def forward_bf16(model, inputs, forced_idx=None):
    """The yardstick: the model cast to bfloat16 (in place) with bfloat16 pixels; every tap returned as float32."""
    model = model.to(torch.bfloat16)
    inputs = dict(inputs, pixel_values=inputs["pixel_values"].to(torch.bfloat16))
    rounded = {}

    def round_inputs(name):
        # the original code builds some float32 tensors itself (the decoder's query positions) and hands them to
        # bfloat16 weights: a model cast to bfloat16 reads them as bfloat16
        def hook(_, args):
            if any(torch.is_tensor(a) and a.dtype == torch.float32 for a in args):
                rounded[name] = True
                return tuple(a.to(torch.bfloat16) if torch.is_tensor(a) and a.is_floating_point() else a for a in args)

        return hook

    hooks = [
        m.register_forward_pre_hook(round_inputs(n))
        for n, m in model.named_modules()
        if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.LayerNorm, torch.nn.GroupNorm))
    ]
    try:
        with fp32_grid_sample():
            taps = forward(model, inputs, forced_idx)
    finally:
        for h in hooks:
            h.remove()
    taps["rounded_inputs"] = sorted(rounded)
    return {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in taps.items()}
