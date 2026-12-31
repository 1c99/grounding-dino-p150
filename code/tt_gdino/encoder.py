# ----- begin licence header (added in the public copy) -----
# Derived from Hugging Face transformers v5.12.1,
#   src/transformers/models/grounding_dino/modeling_grounding_dino.py
# Copyright 2024 IDEA Research and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.
# ----- end licence header -----
"""The six-layer feature enhancer: text-image fusion, text self-attention, deformable self-attention."""

from __future__ import annotations

import ttnn

from . import ops
from .msda import Msda

TEXT_HEADS = 4
FUSION_HEADS = 4


class Fusion:
    def __init__(self, ctx, m):
        self.ctx = ctx
        self.ln_v = ops.LayerNorm(ctx, m.layer_norm_vision)
        self.ln_t = ops.LayerNorm(ctx, m.layer_norm_text)
        a = m.attn
        self.scale = a.scale
        self.q_v = ops.Linear.of(ctx, a.vision_proj)
        self.k_t = ops.Linear.of(ctx, a.text_proj)
        self.v_v = ops.Linear.of(ctx, a.values_vision_proj)
        self.v_t = ops.Linear.of(ctx, a.values_text_proj)
        self.out_v = ops.Linear.of(ctx, a.out_vision_proj)
        self.out_t = ops.Linear.of(ctx, a.out_text_proj)
        self.gamma_v = ops.constant(ctx, m.vision_param.detach().reshape(1, 1, 1, -1))
        self.gamma_t = ops.constant(ctx, m.text_param.detach().reshape(1, 1, 1, -1))

    def __call__(self, vision, text):
        ctx = self.ctx
        vision, text = self.ln_v(vision), self.ln_t(text)
        q = ops.split_heads(ttnn.multiply(self.q_v(vision), self.scale), FUSION_HEADS)
        k = ops.split_heads(self.k_t(text), FUSION_HEADS)
        vv = ops.split_heads(self.v_v(vision), FUSION_HEADS)
        vt = ops.split_heads(self.v_t(text), FUSION_HEADS)
        # The original subtracts the maximum and clamps to +-50000 before both softmaxes; neither changes a softmax
        # for scores of this size.
        scores = ctx.matmul(q, ttnn.transpose(k, 2, 3))
        dv = ops.merge_heads(ctx.matmul(ctx.softmax(scores), vt))
        dt = ops.merge_heads(ctx.matmul(ctx.softmax(ttnn.transpose(scores, 2, 3)), vv))
        vision = ttnn.add(vision, ttnn.multiply(self.out_v(dv), self.gamma_v))
        text = ttnn.add(text, ttnn.multiply(self.out_t(dt), self.gamma_t))
        return vision, text


class TextEnhancer:
    def __init__(self, ctx, m):
        self.ctx = ctx
        a = m.self_attn
        self.scale = a.attention_head_size**-0.5
        self.q, self.k, self.v, self.o = (ops.Linear.of(ctx, x) for x in (a.query, a.key, a.value, a.out_proj))
        self.fc1, self.fc2 = ops.Linear.of(ctx, m.fc1), ops.Linear.of(ctx, m.fc2)
        self.ln1, self.ln2 = ops.LayerNorm(ctx, m.layer_norm_before), ops.LayerNorm(ctx, m.layer_norm_after)

    def __call__(self, text, pos, mask):
        """pos: (1,1,T,256) sine position embedding; mask: (1,1,T,T) additive."""
        x = ttnn.add(text, pos)
        a = ops.attention(self.ctx, self.q(x), self.k(x), self.v(text), TEXT_HEADS, self.scale, mask)
        text = self.ln1(ttnn.add(text, self.o(a)))
        return self.ln2(ttnn.add(text, self.fc2(ops.relu(self.fc1(text)))))


class DeformableLayer:
    def __init__(self, ctx, m, shapes):
        self.attn = Msda(ctx, m.self_attn, shapes)
        self.ln1 = ops.LayerNorm(ctx, m.self_attn_layer_norm)
        self.ln2 = ops.LayerNorm(ctx, m.final_layer_norm)
        self.fc1, self.fc2 = ops.Linear.of(ctx, m.fc1), ops.Linear.of(ctx, m.fc2)

    def __call__(self, x, pos, refs_xy):
        # the value is projected from the states without positions, as in the original
        a = self.attn(ttnn.add(x, pos), x, refs_xy)
        x = self.ln1(ttnn.add(x, a))
        return self.ln2(ttnn.add(x, self.fc2(ops.relu(self.fc1(x)))))


class EncoderLayer:
    def __init__(self, ctx, m, shapes):
        self.fusion = Fusion(ctx, m.fusion_layer)
        self.text = TextEnhancer(ctx, m.text_enhancer_layer)
        self.deform = DeformableLayer(ctx, m.deformable_layer, shapes)

    def __call__(self, vision, text, text_pos, text_mask, vision_pos, refs_xy):
        vision, text = self.fusion(vision, text)
        text = self.text(text, text_pos, text_mask)
        vision = self.deform(vision, vision_pos, refs_xy)
        return vision, text
