"""Small TTNN helpers. Residual streams are float32, matmul operands bfloat16, matmuls HiFi4 with fp32 dest."""

from __future__ import annotations

import torch
import ttnn

ACT = ttnn.bfloat16
RES = ttnn.float32
MINUS = -1e9  # stands in for -inf in additive attention masks


class Ctx:
    def __init__(self, device):
        self.device = device
        self.cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def put(self, x, dtype=RES, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(
            x.contiguous(), dtype=dtype, layout=layout, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def get(self, t):
        return ttnn.to_torch(t).float()

    def bf16(self, x):
        return x if x.dtype == ACT else ttnn.typecast(x, ACT)

    def fp32(self, x):
        return x if x.dtype == RES else ttnn.typecast(x, RES)

    def matmul(self, a, b):
        return ttnn.matmul(self.bf16(a), self.bf16(b), compute_kernel_config=self.cfg, dtype=RES)

    def softmax(self, x, dim=-1):
        return ttnn.softmax(x, dim=dim, compute_kernel_config=self.cfg)


class Linear:
    """torch nn.Linear (or a weight of shape (out, in) with a bias) on the card."""

    def __init__(self, ctx, weight, bias=None):
        self.ctx = ctx
        self.w = ctx.put(weight.detach().t()[None, None], ACT)
        self.b = None if bias is None else ctx.put(bias.detach().reshape(1, 1, 1, -1), RES)

    @classmethod
    def of(cls, ctx, m):
        return cls(ctx, m.weight, m.bias)

    def __call__(self, x):
        y = ttnn.linear(self.ctx.bf16(x), self.w, compute_kernel_config=self.ctx.cfg, dtype=RES)
        return y if self.b is None else ttnn.add(y, self.b)


class LayerNorm:
    def __init__(self, ctx, m):
        self.ctx, self.eps = ctx, m.eps
        self.w = ctx.put(m.weight.detach().reshape(1, 1, 1, -1), RES)
        self.b = ctx.put(m.bias.detach().reshape(1, 1, 1, -1), RES)

    def __call__(self, x):
        return ttnn.layer_norm(x, weight=self.w, bias=self.b, epsilon=self.eps, compute_kernel_config=self.ctx.cfg)


def split_heads(x, heads):
    """(B, 1, N, E) or (1, 1, N, E) -> (B, heads, N, E // heads)."""
    b, _, n, e = x.shape
    x = ttnn.reshape(x, (b, n, heads, e // heads))
    return ttnn.permute(x, (0, 2, 1, 3))


def merge_heads(x):
    b, h, n, d = x.shape
    x = ttnn.permute(x, (0, 2, 1, 3))
    return ttnn.reshape(x, (b, 1, n, h * d))


def attention(ctx, q, k, v, heads, scale, mask=None):
    """q, k, v: (B, 1, N, E) projected states; mask broadcasts to (B, heads, Nq, Nk) and is added to the scores."""
    q, k, v = split_heads(q, heads), split_heads(k, heads), split_heads(v, heads)
    q = ttnn.multiply(q, scale)
    scores = ctx.matmul(q, ttnn.transpose(k, 2, 3))
    if mask is not None:
        scores = ttnn.add(scores, mask)
    probs = ctx.softmax(scores)
    return merge_heads(ctx.matmul(probs, v))


def relu(x):
    return ttnn.relu(x)


def gelu(x):
    return ttnn.gelu(x)


def constant(ctx, x, dtype=RES, layout=ttnn.TILE_LAYOUT):
    return ctx.put(torch.as_tensor(x), dtype, layout)
