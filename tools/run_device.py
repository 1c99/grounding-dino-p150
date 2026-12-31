"""The device step, once, into <run root>/device-<attempt>: each picture three times on the card. Forward 1 chooses its
own proposals (scored: rows S and D). Forward 2 repeats it (not scored: equal bytes and time). Forward 3 is fed the
float32 reference's 900 proposals (scored: rows F). Every tensor read back at a tap is checked for non-finite values."""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import ttnn
from safetensors.torch import load_file, save_file

import common
import rules
from make_refs import SAVED
from tt_gdino import gate, reference
from tt_gdino.model import TTGroundingDino


def run(tt, inputs, forced_idx=None):
    """(saved taps, names of all taps with a non-finite element)."""
    taps, bad = {}, []
    text_len = inputs["input_ids"].shape[1]

    def tap(name, value):
        v = tt.ctx.get(value) if isinstance(value, ttnn.Tensor) else value
        bad.extend(gate.bad_taps({name: v}, text_len))
        if name in SAVED:
            if name in gate.PCC_TAPS:
                v = v.reshape(1, v.shape[-2], v.shape[-1])
            taps[name] = v.contiguous().clone()  # logits and dec_logits_6 share memory

    tt(inputs, tap=tap, forced_idx=forced_idx)
    ttnn.synchronize_device(tt.ctx.device)
    return taps, sorted(set(bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--dry-run", metavar="RUN_ROOT", help="random weights, its own run root")
    ap.add_argument("--retry-after-hang", action="store_true", help="after tt-smi -r, if the ledger holds a card hang")
    args = ap.parse_args()
    rules.check_modules()
    # without it a hung card blocks instead of raising, and the hang cannot be recorded
    rules.require(os.environ.get("TT_METAL_OPERATION_TIMEOUT_SECONDS"), "set TT_METAL_OPERATION_TIMEOUT_SECONDS")
    code, pinned = rules.commit(), rules.pins()
    rules.check_code(pinned)
    rules.check_inputs(args.inputs, pinned)
    weights = rules.check_weights(args.weights, pinned, args.dry_run)
    root = rules.run_root(args.dry_run)
    if args.dry_run:
        rules.check_dry_weights(root, weights)
    environment = common.device_environment()
    refs = os.path.join(root, "refs")
    done = [e for e in rules.ledger(root) if e["step"] == "refs" and e["status"] == "complete"]
    rules.require(done, "the reference step is not complete")
    manifest = json.load(open(os.path.join(refs, "manifest.json")))
    rules.require(manifest["complete"] and manifest["weights_sha256"] == weights, "references of other weights")
    rules.check_commits(manifest["commit"], code)
    for pic in common.PICTURES:
        name = f"{pic}_fp32.safetensors"
        rules.require(common.sha256(os.path.join(refs, name)) == manifest["files"][name]["sha256"], f"{name} changed")
    attempt = rules.claim(root, "device", args.retry_after_hang)
    record = {"commit": code, "freeze_commit": rules.freeze_commit(), "dry_run": bool(args.dry_run), "weights_sha256": weights, "complete": False,
              "environment": environment, "pictures": {}, "files": {}}
    dev = None
    try:
        out = os.path.join(root, f"device-{attempt}")
        os.makedirs(out)
        model = reference.load_model(args.weights)
        dev = ttnn.open_device(device_id=0)
        device_step(TTGroundingDino(dev, model), args.inputs, refs, out, record)
        rules.finish(root, "device", attempt, "complete")
    except BaseException as error:
        rules.finish(root, "device", attempt, rules.status_of(error), repr(error))
        raise
    finally:
        if dev is not None:
            ttnn.close_device(dev)


def device_step(tt, inputs_dir, refs, out, record):
    path = os.path.join(out, "device.json")

    def keep(name, taps):
        target = os.path.join(out, name)
        save_file(taps, target)
        record["files"][name] = {"sha256": common.sha256(target), "bytes": os.path.getsize(target)}
        rules.write_json(path, record)

    for pic in common.PICTURES:
        inputs = load_file(os.path.join(inputs_dir, f"{pic}.safetensors"))
        picture = record["pictures"][pic] = {"nonfinite": {}}
        first, picture["nonfinite"]["dev"] = run(tt, inputs)
        keep(f"{pic}_dev.safetensors", first)
        t0 = time.perf_counter()
        second, picture["nonfinite"]["second"] = run(tt, inputs)
        picture["seconds_second_run_with_taps"] = time.perf_counter() - t0
        picture["equal_bytes"] = all(torch.equal(first[k], second[k]) for k in first)
        forced_idx = load_file(os.path.join(refs, f"{pic}_fp32.safetensors"))["topk"]
        forced, picture["nonfinite"]["forced"] = run(tt, inputs, forced_idx)
        keep(f"{pic}_forced.safetensors", forced)
        print(pic, picture, flush=True)
    record["complete"] = True
    rules.write_json(path, record)


if __name__ == "__main__":
    torch.set_num_threads(common.THREADS)
    main()
