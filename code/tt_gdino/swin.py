# ----- begin licence header (added in the public copy) -----
# Derived from Hugging Face transformers v5.12.1,
#   src/transformers/models/swin/modeling_swin.py
# Copyright 2022 Microsoft Research and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.
# ----- end licence header -----
"""Swin-T backbone (patch 4, window 7), outputs of stages 2 to 4."""

from __future__ import annotations

import torch
import ttnn

from . import ops

WINDOW = 7


def window_mask(h, w, shift):
    """(nW, 49, 49) of 0 and -100 for a shifted block on a padded h x w map."""
    img = torch.zeros(h, w)
    cuts = (slice(0, -WINDOW), slice(-WINDOW, -shift), slice(-shift, None))
    count = 0
    for a in cuts:
        for b in cuts:
            img[a, b] = count
            count += 1
    win = img.reshape(h // WINDOW, WINDOW, w // WINDOW, WINDOW).permute(0, 2, 1, 3).reshape(-1, WINDOW * WINDOW)
    diff = win[:, None, :] - win[:, :, None]
    return torch.where(diff != 0, -100.0, 0.0)


class Block:
    def __init__(self, ctx, m, size):
        self.ctx = ctx
        h, w = self.size = size
        self.pad = ((-h) % WINDOW, (-w) % WINDOW)
        self.shift = m.shift_size
        a = m.attention
        self.heads, self.scale = a.num_attention_heads, a.scaling
        self.q, self.k, self.v, self.o = (ops.Linear.of(ctx, x) for x in (a.q_proj, a.k_proj, a.v_proj, a.o_proj))
        bias = a.relative_position_bias().detach()  # (1, heads, 49, 49)
        if self.shift:
            bias = bias + window_mask(h + self.pad[0], w + self.pad[1], self.shift)[:, None]
        self.bias = ctx.put(bias)
        self.ln1 = ops.LayerNorm(ctx, m.layernorm_before)
        self.ln2 = ops.LayerNorm(ctx, m.layernorm_after)
        self.fc1, self.fc2 = ops.Linear.of(ctx, m.mlp.fc1), ops.Linear.of(ctx, m.mlp.fc2)

    def __call__(self, x):
        """x: (1,1,H*W,C)."""
        ctx = self.ctx
        h, w = self.size
        c = x.shape[-1]
        y = ttnn.reshape(self.ln1(x), (1, h, w, c))
        ph, pw = h + self.pad[0], w + self.pad[1]
        if self.pad != (0, 0):
            y = ttnn.pad(y, [(0, 0), (0, self.pad[0]), (0, self.pad[1]), (0, 0)], value=0.0)
        if self.shift:
            y = ttnn.roll(y, [-self.shift, -self.shift], [1, 2])
        nh, nw = ph // WINDOW, pw // WINDOW
        n = nh * nw
        y = ttnn.reshape(y, (nh, WINDOW, nw, WINDOW * c))
        y = ttnn.permute(y, (0, 2, 1, 3))
        y = ttnn.reshape(y, (1, n, WINDOW * WINDOW, c))
        q, k, v = (ops.split_heads(ttnn.reshape(f(y), (n, 1, WINDOW * WINDOW, c)), self.heads)
                   for f in (self.q, self.k, self.v))
        scores = ctx.matmul(ttnn.multiply(q, self.scale), ttnn.transpose(k, 2, 3))
        probs = ctx.softmax(ttnn.add(scores, self.bias))
        a = ops.merge_heads(ctx.matmul(probs, v))  # (windows, 1, 49, C)
        a = self.o(ttnn.reshape(a, (1, n, WINDOW * WINDOW, c)))
        a = ttnn.reshape(a, (nh, nw, WINDOW, WINDOW * c))
        a = ttnn.permute(a, (0, 2, 1, 3))
        a = ttnn.reshape(a, (1, ph, pw, c))
        if self.shift:
            a = ttnn.roll(a, [self.shift, self.shift], [1, 2])
        if self.pad != (0, 0):
            a = ttnn.slice(a, [0, 0, 0, 0], [1, h, w, c])
        x = ttnn.add(x, ttnn.reshape(a, (1, 1, h * w, c)))
        return ttnn.add(x, self.fc2(ops.gelu(self.fc1(self.ln2(x)))))


class Merge:
    def __init__(self, ctx, m, size):
        self.size = size
        self.norm = ops.LayerNorm(ctx, m.norm)
        self.reduction = ops.Linear(ctx, m.reduction.weight)

    def __call__(self, x):
        h, w = self.size
        c = x.shape[-1]
        y = ttnn.reshape(x, (1, h, w, c))
        if h % 2 or w % 2:
            y = ttnn.pad(y, [(0, 0), (0, h % 2), (0, w % 2), (0, 0)], value=0.0)
            h, w = h + h % 2, w + w % 2
        parts = [ttnn.slice(y, [0, r, col, 0], [1, h, w, c], [1, 2, 2, 1]) for col in (0, 1) for r in (0, 1)]
        y = ttnn.reshape(ttnn.concat(parts, dim=3), (1, 1, h // 2 * (w // 2), 4 * c))
        return self.reduction(self.norm(y))


class Swin:
    def __init__(self, ctx, backbone, height, width):
        """backbone: transformers SwinBackbone."""
        assert height % 4 == 0 and width % 4 == 0, "patch padding is not implemented"
        self.ctx = ctx
        emb = backbone.swin.embeddings
        conv = emb.patch_embeddings.projection
        self.patch = ops.Linear(ctx, conv.weight.detach().reshape(conv.out_channels, -1), conv.bias)
        self.embed_norm = ops.LayerNorm(ctx, emb.norm)
        size = (height // 4, width // 4)
        self.stages, self.sizes = [], []
        for stage in backbone.swin.encoder.layers:
            blocks = [Block(ctx, b, size) for b in stage.blocks]
            self.sizes.append(size)
            merge = None if stage.downsample is None else Merge(ctx, stage.downsample, size)
            self.stages.append((blocks, merge))
            size = ((size[0] + 1) // 2, (size[1] + 1) // 2)
        self.norms = [ops.LayerNorm(ctx, backbone.hidden_states_norms[n]) for n in backbone.out_features]
        self.height, self.width = height, width

    def patches(self, pixels):
        """(1,3,H,W) on the host -> (1,1,H/4*W/4,48): a pure rearrangement; the convolution is the card's matmul."""
        h, w = self.height // 4, self.width // 4
        p = pixels.reshape(3, h, 4, w, 4).permute(1, 3, 0, 2, 4).reshape(1, 1, h * w, 48)
        return self.ctx.put(p)

    def __call__(self, pixels, tap=None):
        x = self.embed_norm(self.patch(self.patches(pixels)))
        feats = []
        for i, (blocks, merge) in enumerate(self.stages):
            for block in blocks:
                x = block(x)
            if i > 0:
                f = self.norms[i - 1](x)
                feats.append((f, self.sizes[i]))
                if tap is not None:
                    tap(f"swin_stage{i + 1}", f)
            if merge is not None:
                x = merge(x)
        return feats
