"""After the freeze, once: the CPU references of the three pictures (float32, bfloat16, and bfloat16 fed float32's 900
proposals) and their manifest, in <run root>/refs."""

from __future__ import annotations

import argparse
import os

import torch
from safetensors.torch import load_file, save_file

import common
import rules
from tt_gdino import reference

SAVED = ("vision_in", "text_in", "enc_vision", "enc_text", "enc_score", "topk",
         *(f"dec_logits_{i}" for i in range(1, 7)), "logits", "pred_boxes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--dry-run", metavar="RUN_ROOT", help="random weights, its own run root")
    args = ap.parse_args()
    rules.check_modules()
    env, code, pinned = common.environment(), rules.commit(), rules.pins()
    rules.check_code(pinned)
    rules.check_inputs(args.inputs, pinned)
    weights = rules.check_weights(args.weights, pinned, args.dry_run)
    root = rules.run_root(args.dry_run)
    if args.dry_run:
        rules.check_dry_weights(root, weights)
    attempt = rules.claim(root, "refs")
    try:
        references(args, root, {"commit": code, "freeze_commit": rules.freeze_commit(), "environment": env, "dry_run": bool(args.dry_run),
                                "weights_sha256": weights, "inputs": pinned["inputs"], "complete": False,
                                "rounded_inputs_bf16": {}, "files": {}})
    except BaseException as error:
        rules.finish(root, "refs", attempt, "exception", repr(error))
        raise
    rules.finish(root, "refs", attempt, "complete")


def references(args, root, manifest):
    out = os.path.join(root, "refs")
    os.makedirs(out)
    record = os.path.join(out, "manifest.json")
    for role in ("fp32", "bf16", "bf16_forced"):
        model = reference.load_model(args.weights)  # a fresh load: the bfloat16 cast is in place
        for pic in common.PICTURES:
            inputs = load_file(os.path.join(args.inputs, f"{pic}.safetensors"))
            if role == "fp32":
                taps = reference.forward(model, inputs)
            else:
                idx = None
                if role == "bf16_forced":
                    idx = load_file(os.path.join(out, f"{pic}_fp32.safetensors"))["topk"]
                taps = reference.forward_bf16(model, inputs, idx)
                manifest["rounded_inputs_bf16"].setdefault(pic, {})[role] = taps["rounded_inputs"]
            name = f"{pic}_{role}.safetensors"
            path = os.path.join(out, name)
            save_file({k: (taps[k] if k == "topk" else taps[k].float()).contiguous() for k in SAVED}, path)
            manifest["files"][name] = {"sha256": common.sha256(path), "bytes": os.path.getsize(path)}
            rules.write_json(record, manifest)
            print(role, pic, "done", flush=True)
    manifest["complete"] = True
    rules.write_json(record, manifest)


if __name__ == "__main__":
    torch.set_num_threads(common.THREADS)
    main()
