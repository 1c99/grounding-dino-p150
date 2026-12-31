"""Before the freeze: store the processor's tensors of the three pictures; with --admit, run the float32 CPU model
once per picture and print only how many boxes it returns."""

from __future__ import annotations

import argparse
import json
import os

import torch
from safetensors.torch import save_file

import common
import rules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--pictures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--admit", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(common.THREADS)
    proc = common.processor(args.weights)
    os.makedirs(rules.outside_repo(args.out))  # P2.safetensors is private data
    model = None
    if args.admit:
        from tt_gdino import reference

        common.environment()
        model = reference.load_model(args.weights)
    record = {}
    for pic, (name, prompt, crop, private) in common.PICTURES.items():
        tensors, size = common.make_inputs(proc, args.pictures, pic)
        path = os.path.join(args.out, f"{pic}.safetensors")
        save_file(tensors, path)
        record[pic] = {"file": name, "prompt": prompt, "crop": crop, "private_picture": private,
                       "picture_sha256": common.sha256(os.path.join(args.pictures, name)),
                       "size_after_crop": size, "tokens": tensors["input_ids"].shape[1],
                       "inputs_sha256": common.sha256(path)}
        if model is not None:
            with torch.no_grad():
                out = model(**tensors)
            found = proc.post_process_grounded_object_detection(
                out, tensors["input_ids"], threshold=0.25, text_threshold=0.25, target_sizes=[(480, 640)])[0]
            record[pic]["fp32_boxes"] = len(found["scores"])
        print(json.dumps({pic: record[pic]}), flush=True)
    with open(os.path.join(args.out, "inputs.json"), "w") as f:
        json.dump(record, f, indent=1)


if __name__ == "__main__":
    main()
