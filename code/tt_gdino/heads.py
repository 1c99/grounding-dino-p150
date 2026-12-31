# ----- begin licence header (added in the public copy) -----
# Derived from Hugging Face transformers v5.12.1,
#   src/transformers/models/grounding_dino/modeling_grounding_dino.py
# Copyright 2024 IDEA Research and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.
# ----- end licence header -----
"""Two-stage query selection."""

from __future__ import annotations

import torch
import ttnn

from . import ops
from .decoder import MLP

NUM_QUERIES = 900


def proposals(shapes):
    """The encoder's grid of proposal boxes as logits (inf where a proposal is invalid) and the valid flags."""
    parts = []
    for level, (h, w) in enumerate(shapes):
        gy, gx = torch.meshgrid(
            torch.linspace(0, h - 1, h, dtype=torch.float32),
            torch.linspace(0, w - 1, w, dtype=torch.float32),
            indexing="ij",
        )
        grid = (torch.stack([gx, gy], -1) + 0.5) / torch.tensor([w, h], dtype=torch.float32)
        wh = torch.ones_like(grid) * 0.05 * (2.0**level)
        parts.append(torch.cat((grid, wh), -1).view(1, -1, 4))
    p = torch.cat(parts, 1)
    valid = ((p > 0.01) & (p < 0.99)).all(-1, keepdim=True)
    logit = torch.log(p / (1 - p)).masked_fill(~valid, float("inf"))
    return logit, valid


class Selection:
    """Scores and box deltas are computed on the card; the top-900 choice and the gather of the chosen boxes run on
    the host (ties and order decide which queries exist)."""

    def __init__(self, ctx, model, shapes):
        m = model.model
        self.ctx = ctx
        self.proj = ops.Linear.of(ctx, m.enc_output)
        self.norm = ops.LayerNorm(ctx, m.enc_output_norm)
        self.box = MLP(ctx, m.encoder_output_bbox_embed)
        self.prop_logit, valid = proposals(shapes)
        self.valid = ops.constant(ctx, valid.float().reshape(1, 1, -1, 1))
        self.target = ops.constant(ctx, m.query_position_embeddings.weight.detach()[None, None])

    def __call__(self, memory, text, tap=None, forced_idx=None):
        ctx = self.ctx
        obj = self.norm(self.proj(ttnn.multiply(memory, self.valid)))
        scores = ctx.matmul(obj, ttnn.transpose(text, 2, 3))  # (1,1,S,T)
        best = ctx.get(ttnn.max(scores, dim=3, keepdim=True)).reshape(1, -1)
        if tap is not None:
            tap("enc_scores_all", scores)
            tap("enc_score", best)
        idx = torch.topk(best, NUM_QUERIES, dim=1)[1] if forced_idx is None else forced_idx
        delta = ctx.get(self.box(obj))
        if tap is not None:
            tap("box_delta", delta)
        coords = delta.reshape(1, -1, 4) + self.prop_logit  # on the host, in float32, before the gather
        chosen = torch.gather(coords, 1, idx[..., None].repeat(1, 1, 4))
        return self.target, ctx.put(chosen[None]), idx
