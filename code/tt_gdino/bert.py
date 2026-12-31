# ----- begin licence header (added in the public copy) -----
# Derived from Hugging Face transformers v5.12.1,
#   src/transformers/models/bert/modeling_bert.py
# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.
# ----- end licence header -----
"""The BERT-base text encoder and its projection to 256."""

from __future__ import annotations

import torch
import ttnn

from . import ops


class Layer:
    def __init__(self, ctx, m):
        a = m.attention
        self.ctx, self.heads = ctx, a.self.num_attention_heads
        self.scale = a.self.attention_head_size**-0.5
        self.q, self.k, self.v = (ops.Linear.of(ctx, x) for x in (a.self.query, a.self.key, a.self.value))
        self.o = ops.Linear.of(ctx, a.output.dense)
        self.ln1 = ops.LayerNorm(ctx, a.output.LayerNorm)
        self.up = ops.Linear.of(ctx, m.intermediate.dense)
        self.down = ops.Linear.of(ctx, m.output.dense)
        self.ln2 = ops.LayerNorm(ctx, m.output.LayerNorm)

    def __call__(self, x, mask):
        a = ops.attention(self.ctx, self.q(x), self.k(x), self.v(x), self.heads, self.scale, mask)
        x = self.ln1(ttnn.add(x, self.o(a)))
        return self.ln2(ttnn.add(x, self.down(ops.gelu(self.up(x)))))


class Bert:
    def __init__(self, ctx, model):
        m = model.model
        self.ctx = ctx
        e = m.text_backbone.embeddings
        self.words = ctx.put(e.word_embeddings.weight.detach(), ops.ACT, ttnn.ROW_MAJOR_LAYOUT)
        self.positions = e.position_embeddings.weight.detach()
        self.types = e.token_type_embeddings.weight.detach()
        self.ln = ops.LayerNorm(ctx, e.LayerNorm)
        self.layers = [Layer(ctx, x) for x in m.text_backbone.encoder.layer]
        self.proj = ops.Linear.of(ctx, m.text_projection)

    def __call__(self, input_ids, token_type_ids, position_ids, attend):
        """input_ids etc: (1,T) int64 on the host; attend: (1,T,T) bool, True where a token may look."""
        ctx = self.ctx
        ids = ctx.put(input_ids, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        x = ttnn.embedding(ids, self.words, layout=ttnn.TILE_LAYOUT)
        x = ttnn.reshape(x, (1, 1, input_ids.shape[1], self.words.shape[-1]))
        add = self.positions[position_ids] + self.types[token_type_ids]
        x = self.ln(ttnn.add(ctx.fp32(x), ctx.put(add[None])))
        mask = ctx.put(torch.where(attend, 0.0, ops.MINUS)[None])
        for layer in self.layers:
            x = layer(x, mask)
        return self.proj(x)
