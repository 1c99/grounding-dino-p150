# ----- begin licence header (added in the public copy) -----
# Derived from Hugging Face transformers v5.12.1,
#   src/transformers/models/deformable_detr/modeling_deformable_detr.py
# Copyright 2022 SenseTime and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.
# ----- end licence header -----
"""Multi-scale deformable attention with ttnn.experimental.fused_msda_from_offsets (V2).

The reference points stay float32 inside the op (bfloat16 sampling locations move in steps of about 0.3 pixel on the
largest map, measured in docs/dev/probe_msda_1.json). The op takes offsets in pixels of each level, so the 2-d case
(encoder) passes them raw, and the 4-d box case (decoder) folds the box size into them first.
"""

from __future__ import annotations

import torch
import ttnn

from . import ops

HEADS, LEVELS, POINTS, HEAD_DIM = 8, 4, 4, 32


class Msda:
    def __init__(self, ctx, m, shapes):
        """m: transformers GroundingDinoMultiscaleDeformableAttention. shapes: [(H, W)] per level."""
        self.ctx, self.shapes = ctx, [tuple(s) for s in shapes]
        self.value_proj = ops.Linear.of(ctx, m.value_proj)
        self.offsets = ops.Linear.of(ctx, m.sampling_offsets)
        self.weights = ops.Linear.of(ctx, m.attention_weights)
        self.output_proj = ops.Linear.of(ctx, m.output_proj)
        # 0.5 / points * (W, H) of the level, repeated per point: turns (offset / P * box_wh * 0.5) into pixels
        fold = [x for h, w in self.shapes for _ in range(POINTS) for x in (w * 0.5 / POINTS, h * 0.5 / POINTS)]
        self.box_fold = ops.constant(ctx, torch.tensor(fold, dtype=torch.float32).reshape(1, 1, 1, -1))

    def __call__(self, hidden, memory, refs_xy, box_wh=None):
        """hidden: (1,1,Q,256) queries with positions added; memory: (1,1,S,256).
        refs_xy: (1,Q,L,2) float32 ROW_MAJOR in [0,1]; box_wh: (1,1,Q,2) for 4-d reference boxes."""
        ctx = self.ctx
        q = hidden.shape[2]
        s = memory.shape[2]
        value = ttnn.to_layout(ctx.bf16(self.value_proj(memory)), ttnn.ROW_MAJOR_LAYOUT)
        value = ttnn.reshape(value, (1, s, HEADS * HEAD_DIM))
        off = ttnn.reshape(self.offsets(hidden), (1, q, HEADS, LEVELS * POINTS * 2))
        if box_wh is not None:
            wh = ttnn.repeat(ttnn.reshape(box_wh, (1, q, 1, 2)), (1, 1, 1, LEVELS * POINTS))
            off = ttnn.multiply(off, ttnn.multiply(wh, self.box_fold))
        off = ttnn.to_layout(ctx.bf16(off), ttnn.ROW_MAJOR_LAYOUT)
        att = ttnn.reshape(self.weights(hidden), (1, q, HEADS, LEVELS * POINTS))
        att = ttnn.to_layout(ctx.bf16(ctx.softmax(att)), ttnn.ROW_MAJOR_LAYOUT)
        out = ttnn.experimental.fused_msda_from_offsets(
            value, refs_xy, off, att, self.shapes, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        out = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
        return self.output_proj(ttnn.reshape(out, (1, 1, q, HEADS * HEAD_DIM)))
