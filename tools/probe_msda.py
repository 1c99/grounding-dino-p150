"""First card probe: ttnn.experimental.fused_msda (V1 and V2) on seeded random tensors at this model's shapes.

Reference: transformers' MultiScaleDeformableAttention on the CPU in fp32, and the same with every op input rounded to
bf16 (the float32 reference points of V2 stay float32 in both). Not an accuracy result: random tensors.
"""

from __future__ import annotations

import argparse
import json
import time

import torch
import ttnn
from transformers.models.grounding_dino.modeling_grounding_dino import MultiScaleDeformableAttention

from tt_gdino.levels import spatial_shapes

B, H, L, P, D = 1, 8, 4, 4, 32


def cpu_msda(value, locations, weights, shapes):
    start = [0]
    for h, w in shapes[:-1]:
        start.append(start[-1] + h * w)
    return MultiScaleDeformableAttention()(
        value, torch.tensor(shapes), shapes, torch.tensor(start), locations, weights, 64
    )


def round_bf16(x):
    return x.to(torch.bfloat16).to(torch.float32)


def make_inputs(q, shapes, seed):
    g = torch.Generator().manual_seed(seed)
    s = sum(h * w for h, w in shapes)
    value = torch.randn(B, s, H, D, generator=g)
    refs = torch.rand(B, q, L, 2, generator=g)
    refs = refs[:, :, :1, :].expand(B, q, L, 2).contiguous()
    sizes = torch.tensor([[w, h] for h, w in shapes], dtype=torch.float32)
    offsets = torch.randn(B, q, H, L, P, 2, generator=g) * 3.0
    weights = torch.randn(B, q, H, L * P, generator=g).softmax(-1).view(B, q, H, L, P)
    return value, refs, offsets, weights, sizes


def locations_of(refs, offsets, sizes):
    return refs[:, :, None, :, None, :] + offsets / sizes[None, None, None, :, None, :]


def compare(out, ref):
    a, b = out.flatten().double(), ref.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return {
        "pcc": float((a @ b) / (a.norm() * b.norm())),
        "max_abs": float((out - ref).abs().max()),
        "mean_abs": float((out - ref).abs().mean()),
    }


def run_device(dev, mode, value, refs, offsets, weights, locations, shapes, mem):
    def put(x, dtype=ttnn.bfloat16):
        return ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)

    b, q = refs.shape[0], refs.shape[1]
    tv = put(value.reshape(b, value.shape[1], H * D))
    tw = put(weights.reshape(b, q, H, L * P))
    if mode == "v1":
        args = [tv, put(locations.reshape(b, q, H, L * P * 2)), tw]
        fn = ttnn.experimental.fused_msda
    else:
        args = [tv, put(refs, ttnn.float32), put(offsets.reshape(b, q, H, L * P * 2)), tw]
        fn = ttnn.experimental.fused_msda_from_offsets
    times, outs = [], []
    for _ in range(3):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = fn(*args, shapes, memory_config=mem)
        ttnn.synchronize_device(dev)
        times.append((time.perf_counter() - t0) * 1e3)
        outs.append(ttnn.to_torch(out).float())
        ttnn.deallocate(out)
    for t in args:
        ttnn.deallocate(t)
    return outs, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="480x640,800x1066")
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()
    dev = ttnn.open_device(device_id=0)
    results = []
    try:
        for size in args.sizes.split(","):
            hh, ww = (int(v) for v in size.split("x"))
            shapes = spatial_shapes(hh, ww)
            s = sum(h * w for h, w in shapes)
            for name, q in (("enc", s), ("dec", 900)):
                value, refs, offsets, weights, sizes = make_inputs(q, shapes, args.seed)
                locations = locations_of(refs, offsets, sizes)
                cpu = cpu_msda(value, locations, weights, shapes)
                outside = float(((locations < 0) | (locations > 1)).any(-1).float().mean())
                cpu_bf = {
                    "v1": cpu_msda(round_bf16(value), round_bf16(locations), round_bf16(weights), shapes),
                    "v2": cpu_msda(
                        round_bf16(value),
                        locations_of(refs, round_bf16(offsets), sizes),
                        round_bf16(weights),
                        shapes,
                    ),
                }
                for mode in ("v1", "v2"):
                    row = {"size": size, "case": name, "q": q, "s": s, "shapes": shapes, "mode": mode,
                           "share_of_points_outside": outside}
                    for mem_name, mem in (("l1", ttnn.L1_MEMORY_CONFIG), ("dram", ttnn.DRAM_MEMORY_CONFIG)):
                        try:
                            outs, times = run_device(dev, mode, value, refs, offsets, weights, locations, shapes, mem)
                        except Exception as exc:  # recorded, the next memory config is tried
                            row[mem_name] = {"error": str(exc).splitlines()[0][:300]}
                            continue
                        got = outs[0]
                        bf_err = compare(cpu_bf[mode], cpu)
                        dev_err = compare(got, cpu)
                        row[mem_name] = {
                            "vs_fp32": dev_err,
                            "bf16_input_cpu_vs_fp32": bf_err,
                            "vs_bf16_input_cpu": compare(got, cpu_bf[mode]),
                            "equal_bytes_3_runs": all(torch.equal(got, o) for o in outs[1:]),
                            "check_pass": bool(
                                dev_err["pcc"] >= 0.999 and dev_err["max_abs"] <= 3 * bf_err["max_abs"]
                            ),
                            "ms_runs": [round(t, 2) for t in times],
                        }
                        break
                    print(json.dumps(row), flush=True)
                    results.append(row)
    finally:
        ttnn.close_device(dev)
        with open(args.out, "w") as f:
            json.dump({"seed": args.seed, "rows": results}, f, indent=1)


if __name__ == "__main__":
    main()
