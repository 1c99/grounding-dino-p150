# ----- begin licence header (added in the public copy) -----
# Derived from Hugging Face transformers v5.12.1,
#   src/transformers/models/grounding_dino/modeling_grounding_dino.py
# Copyright 2024 IDEA Research and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.
# ----- end licence header -----
"""The whole model on the card. The host does: pixel rearrangement into patches, constant tables, the top-900
selection (with the float32 add of the box deltas to the proposal logits) and gather, and padding the class logits
to 256 columns."""

from __future__ import annotations

import torch
import ttnn
from transformers.models.grounding_dino.modeling_grounding_dino import (
    GroundingDinoEncoder,
    encode_sinusoidal_position_embedding,
    generate_masks_with_special_tokens_and_transfer_map,
)

from . import ops
from .bert import Bert
from .decoder import Decoder
from .encoder import EncoderLayer
from .heads import Selection
from .levels import spatial_shapes
from .neck import Neck
from .swin import Swin


def vision_positions(model, shapes):
    """Sine position embeddings plus the level embedding, (1,S,256): constants for a fixed input size."""
    m = model.model
    parts = []
    for level, (h, w) in enumerate(shapes):
        x = torch.zeros(1, 1, h, w)
        pos = m.backbone.position_embedding(x, torch.ones(1, h, w, dtype=torch.bool))
        parts.append(pos.flatten(2).transpose(1, 2) + m.level_embed[level].view(1, 1, -1))
    return torch.cat(parts, 1).detach()


def encoder_refs(shapes):
    ratios = torch.ones(1, len(shapes), 2)
    return GroundingDinoEncoder.get_reference_points(shapes, ratios, device="cpu")


def text_constants(input_ids):
    """(position ids, attend mask (1,T,T), text sine positions (1,T,256))."""
    attend, position_ids = generate_masks_with_special_tokens_and_transfer_map(input_ids)
    pos = encode_sinusoidal_position_embedding(position_ids[..., None], num_pos_feats=256)
    return position_ids, attend, pos


class TTGroundingDino:
    def __init__(self, device, model, height=480, width=640):
        """model: transformers GroundingDinoForObjectDetection (its weights are copied to the card)."""
        self.ctx = ctx = ops.Ctx(device)
        self.shapes = spatial_shapes(height, width)
        m = model.model
        self.swin = Swin(ctx, m.backbone.conv_encoder.model, height, width)
        self.neck = Neck(ctx, m.input_proj_vision)
        self.bert = Bert(ctx, model)
        self.encoder = [EncoderLayer(ctx, x, self.shapes) for x in m.encoder.layers]
        self.selection = Selection(ctx, model, self.shapes)
        self.decoder = Decoder(ctx, model, self.shapes)
        self.class_tables = model.config.max_text_len
        self.vision_pos = ctx.put(vision_positions(model, self.shapes)[None])
        self.enc_refs = ctx.put(encoder_refs(self.shapes), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)

    def encode_text(self, inputs):
        ids = inputs["input_ids"]
        position_ids, attend, pos = text_constants(ids)
        text = self.bert(ids, inputs["token_type_ids"], position_ids, attend)
        mask = self.ctx.put(torch.where(attend, 0.0, ops.MINUS)[None])
        return text, self.ctx.put(pos[None]), mask

    def vision(self, pixels, tap=None):
        return ttnn.concat(self.neck(self.swin(pixels, tap)), dim=2)

    def encode(self, vision, text, text_pos, text_mask):
        for layer in self.encoder:
            vision, text = layer(vision, text, text_pos, text_mask, self.vision_pos, self.enc_refs)
        return vision, text

    def class_logits(self, states, text):
        """(1,Q,max_text_len), -inf beyond the prompt."""
        out = self.ctx.get(self.ctx.matmul(states, ttnn.transpose(text, 2, 3)))[0]
        full = torch.full((1, out.shape[1], self.class_tables), float("-inf"))
        full[..., : out.shape[-1]] = out
        return full

    def __call__(self, inputs, tap=None, forced_idx=None):
        """inputs: the processor's tensors. tap(name, value) receives host or card tensors by gate name."""
        note = tap or (lambda name, value: None)
        text, text_pos, text_mask = self.encode_text(inputs)
        vision = self.vision(inputs["pixel_values"], note)
        note("vision_in", vision)
        note("text_in", text)
        vision, text = self.encode(vision, text, text_pos, text_mask)
        note("enc_vision", vision)
        note("enc_text", text)
        target, chosen, idx = self.selection(vision, text, note, forced_idx)
        note("topk", idx)
        layers = self.decoder(target, chosen, vision, text, note)
        out = {}
        for i, (states, ref_logit) in enumerate(layers):
            logits = self.class_logits(states, text)
            box_logit = ttnn.add(self.decoder.box_heads[i](states), ref_logit)
            note(f"box_logit_{i + 1}", box_logit)
            boxes = ttnn.sigmoid(box_logit)
            note(f"dec_logits_{i + 1}", logits)
            out = {"logits": logits, "pred_boxes": self.ctx.get(boxes)[0]}
        note("logits", out["logits"])
        note("pred_boxes", out["pred_boxes"])
        return out
