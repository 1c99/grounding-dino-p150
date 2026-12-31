"""Development check on random weights (not accuracy): the card model against transformers on the CPU, per tap."""

from __future__ import annotations

import argparse
import json
import time

import torch
import ttnn

from tt_gdino import reference
from tt_gdino.model import TTGroundingDino


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    keep = torch.isfinite(a) & torch.isfinite(b)
    a, b = a[keep] - a[keep].mean(), b[keep] - b[keep].mean()
    return float((a @ b) / (a.norm() * b.norm()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="directory with config.json; the weights are random")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model = reference.random_model(reference.config_from(args.weights))
    inputs = reference.random_inputs()
    t0 = time.time()
    cpu = reference.forward(model, inputs)
    print(f"cpu forward {time.time() - t0:.1f} s", flush=True)
    dev = ttnn.open_device(device_id=0)
    rows = {}
    try:
        tt = TTGroundingDino(dev, model)

        label = [""]

        def tap(name, value):
            if name not in cpu:
                return
            v = tt.ctx.get(value) if isinstance(value, ttnn.Tensor) else value
            want = cpu[name]
            if name == "topk":
                rows[label[0] + name] = {"shared": len(set(v[0].tolist()) & set(want[0].tolist())) / v.shape[1]}
            else:
                if name.startswith("swin_stage"):
                    want = want.permute(0, 2, 3, 1)
                rows[label[0] + name] = {"pcc": pcc(v.reshape(want.shape), want)}
            print(label[0] + name, rows[label[0] + name], flush=True)

        t0 = time.time()
        tt(inputs, tap=tap)
        print(f"card forward, first (compiles): {time.time() - t0:.1f} s", flush=True)
        # the decoder again with the CPU's 900 proposals, which separates the selection from the arithmetic
        label[0] = "forced_"
        tt(inputs, tap=tap, forced_idx=cpu["topk"])
    finally:
        ttnn.close_device(dev)
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
