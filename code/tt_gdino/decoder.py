# ----- begin licence header (added in the public copy) -----
# Derived from Hugging Face transformers v5.12.1,
#   src/transformers/models/grounding_dino/modeling_grounding_dino.py
# Copyright 2024 IDEA Research and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.
# ----- end licence header -----
"""The six-layer cross-modality decoder with iterative box refinement, all on the card."""

from __future__ import annotations

import math

import torch
import ttnn

from . import ops
from .msda import LEVELS, Msda

LOGIT_LIMIT = math.log((1 - 1e-5) / 1e-5)  # torch.special.logit(x, eps=1e-5) clips here


class Attention:
    def __init__(self, ctx, m):
        self.ctx, self.heads = ctx, m.num_attention_heads
        self.scale = m.attention_head_size**-0.5
        self.q, self.k, self.v, self.o = (ops.Linear.of(ctx, x) for x in (m.query, m.key, m.value, m.out_proj))

    def __call__(self, q, k, v):
        return self.o(ops.attention(self.ctx, self.q(q), self.k(k), self.v(v), self.heads, self.scale))


class DecoderLayer:
    def __init__(self, ctx, m, shapes):
        self.self_attn = Attention(ctx, m.self_attn)
        self.text_attn = Attention(ctx, m.encoder_attn_text)
        self.cross = Msda(ctx, m.encoder_attn, shapes)
        self.ln1 = ops.LayerNorm(ctx, m.self_attn_layer_norm)
        self.ln2 = ops.LayerNorm(ctx, m.encoder_attn_text_layer_norm)
        self.ln3 = ops.LayerNorm(ctx, m.encoder_attn_layer_norm)
        self.ln4 = ops.LayerNorm(ctx, m.final_layer_norm)
        self.fc1, self.fc2 = ops.Linear.of(ctx, m.fc1), ops.Linear.of(ctx, m.fc2)

    def __call__(self, h, query_pos, memory, text, refs_xy, box_wh):
        x = ttnn.add(h, query_pos)
        h = self.ln1(ttnn.add(h, self.self_attn(x, x, h)))
        h = self.ln2(ttnn.add(h, self.text_attn(ttnn.add(h, query_pos), text, text)))
        h = self.ln3(ttnn.add(h, self.cross(ttnn.add(h, query_pos), memory, refs_xy, box_wh)))
        return self.ln4(ttnn.add(h, self.fc2(ops.relu(self.fc1(h)))))


class MLP:
    def __init__(self, ctx, m):
        self.layers = [ops.Linear.of(ctx, x) for x in m.layers]

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = ops.relu(layer(x))
        return self.layers[-1](x)


class SineOfBoxes:
    """encode_sinusoidal_position_embedding of (1,1,Q,4) boxes: [y, x, w, h] x 128 values each."""

    def __init__(self, ctx, num_pos_feats=128, temperature=10000):
        dim_t = temperature ** (2 * (torch.arange(num_pos_feats) // 2).float() / num_pos_feats)
        self.freq = ops.constant(ctx, (2 * math.pi / dim_t[0::2]).reshape(1, 1, 1, -1))

    def __call__(self, coords):
        """coords: list of four (1,1,Q,1) tensors in the order x, y, w, h."""
        n = self.freq.shape[-1]
        parts = []
        for i in (1, 0, 2, 3):
            angle = ttnn.multiply(ttnn.repeat(coords[i], (1, 1, 1, n)), self.freq)
            q = angle.shape[2]
            s = ttnn.reshape(ttnn.sin(angle), (1, q, n, 1))
            c = ttnn.reshape(ttnn.cos(angle), (1, q, n, 1))
            parts.append(ttnn.reshape(ttnn.concat([s, c], dim=3), (1, 1, q, 2 * n)))
        return ttnn.concat(parts, dim=3)


class Boxes:
    """A set of Q reference boxes kept as logits, clipped where torch.special.logit(eps=1e-5) clips."""

    def __init__(self, logit):
        self.sig = ttnn.sigmoid(logit)  # (1,1,Q,4)
        self.logit = ttnn.clamp(logit, min=-LOGIT_LIMIT, max=LOGIT_LIMIT)

    def _part(self, a, b):
        return ttnn.slice(self.sig, [0, 0, 0, a], [1, 1, self.sig.shape[2], b])

    def columns(self):
        return [self._part(i, i + 1) for i in range(4)]

    def xy_wh(self):
        q = self.sig.shape[2]
        refs = ttnn.repeat(ttnn.reshape(self._part(0, 2), (1, q, 1, 2)), (1, 1, LEVELS, 1))
        return ttnn.to_layout(refs, ttnn.ROW_MAJOR_LAYOUT), self._part(2, 4)


class Decoder:
    def __init__(self, ctx, model, shapes):
        """model: transformers GroundingDinoForObjectDetection."""
        dec = model.model.decoder
        self.layers = [DecoderLayer(ctx, m, shapes) for m in dec.layers]
        self.ref_head = MLP(ctx, dec.reference_points_head)
        self.norm = ops.LayerNorm(ctx, dec.layer_norm)
        self.sine = SineOfBoxes(ctx)
        self.box_heads = [MLP(ctx, m) for m in model.bbox_embed]

    def __call__(self, target, init_logit, memory, text, tap=None):
        """target (1,1,Q,256), init_logit (1,1,Q,4): the selected queries and their box logits.
        Returns per layer (normed states, reference logit the layer started from)."""
        h, ref = target, Boxes(init_logit)
        out = []
        for i, layer in enumerate(self.layers):
            query_pos = self.ref_head(self.sine(ref.columns()))
            refs_xy, wh = ref.xy_wh()
            h = layer(h, query_pos, memory, text, refs_xy, wh)
            normed = self.norm(h)
            out.append((normed, ref.logit))
            if tap is not None:
                tap(f"dec_hidden_{i + 1}", normed)
            if i + 1 < len(self.layers):
                refined = ttnn.add(self.box_heads[i](h), ref.logit)
                if tap is not None:
                    tap(f"ref_logit_{i + 1}", refined)
                ref = Boxes(refined)
        return out
