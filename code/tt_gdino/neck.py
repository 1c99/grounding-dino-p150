# ----- begin licence header (added in the public copy) -----
# Derived from Hugging Face transformers v5.12.1,
#   src/transformers/models/grounding_dino/modeling_grounding_dino.py
# Copyright 2024 IDEA Research and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.
# ----- end licence header -----
"""Input projections (1x1 conv + GroupNorm(32) per level, one 3x3 stride-2 conv for level 4) on channels-last tokens."""

from __future__ import annotations

import ttnn

from . import ops

GROUPS = 32


class GroupNorm:
    """GroupNorm on (1,1,N,C) tokens: one layer_norm without weights per group over its N*C/32 values."""

    def __init__(self, ctx, m):
        assert m.num_groups == GROUPS
        self.ctx, self.eps = ctx, m.eps
        self.w = ctx.put(m.weight.detach().reshape(1, 1, 1, -1))
        self.b = ctx.put(m.bias.detach().reshape(1, 1, 1, -1))

    def __call__(self, x):
        _, _, n, c = x.shape
        per = c // GROUPS
        y = ttnn.permute(ttnn.reshape(x, (1, n, GROUPS, per)), (0, 2, 1, 3))
        y = ttnn.reshape(y, (1, 1, GROUPS, n * per))
        y = ttnn.layer_norm(y, epsilon=self.eps, compute_kernel_config=self.ctx.cfg)
        y = ttnn.permute(ttnn.reshape(y, (1, GROUPS, n, per)), (0, 2, 1, 3))
        y = ttnn.reshape(y, (1, 1, n, c))
        return ttnn.add(ttnn.multiply(y, self.w), self.b)


class Neck:
    def __init__(self, ctx, input_proj):
        self.levels = []
        for i, seq in enumerate(input_proj):
            conv, norm = seq[0], seq[1]
            if i < len(input_proj) - 1:
                lin = ops.Linear(ctx, conv.weight.detach()[:, :, 0, 0], conv.bias)
            else:  # 3x3 stride 2 pad 1: the nine taps side by side, in (row, col, channel) order
                w = conv.weight.detach().permute(2, 3, 1, 0).reshape(-1, conv.out_channels).t()
                lin = ops.Linear(ctx, w, conv.bias)
            self.levels.append((lin, GroupNorm(ctx, norm)))

    def __call__(self, feats):
        """feats: [((1,1,H*W,C), (H, W))] of stages 2 to 4. Returns the 4 level token tensors."""
        out = [norm(lin(x)) for (x, _), (lin, norm) in zip(feats, self.levels)]
        x, (h, w) = feats[-1]
        c = x.shape[-1]
        # tile layout cannot pad in front, so the border is added in row-major
        img = ttnn.to_layout(ttnn.reshape(x, (1, h, w, c)), ttnn.ROW_MAJOR_LAYOUT)
        img = ttnn.to_layout(ttnn.pad(img, [(0, 0), (1, 1), (1, 1), (0, 0)], value=0.0), ttnn.TILE_LAYOUT)
        oh, ow = (h + 1) // 2, (w + 1) // 2
        taps = [
            ttnn.slice(img, [0, kr, kc, 0], [1, kr + 2 * oh - 1, kc + 2 * ow - 1, c], [1, 2, 2, 1])
            for kr in range(3)
            for kc in range(3)
        ]
        im2col = ttnn.reshape(ttnn.concat(taps, dim=3), (1, 1, oh * ow, 9 * c))
        lin, norm = self.levels[-1]
        out.append(norm(lin(im2col)))
        return out
