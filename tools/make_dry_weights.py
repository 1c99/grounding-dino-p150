"""A dry run's weights: random ones for the pinned config, the other pinned files copied, and the sha256 of the random
model.safetensors recorded in the dry run's own run root, which the scorer requires."""

from __future__ import annotations

import argparse
import os
import shutil

import common
import rules
from tt_gdino import reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="the folder with the pinned config and processor files")
    ap.add_argument("--out", required=True, help="a new folder for the random weights")
    ap.add_argument("--dry-run", required=True, metavar="RUN_ROOT")
    args = ap.parse_args()
    out, root = rules.outside_repo(args.out), rules.run_root(args.dry_run)
    os.makedirs(out)
    reference.random_model(reference.config_from(args.weights)).save_pretrained(out, safe_serialization=True)
    for name in rules.pins()["weights"]:
        if name not in (rules.WEIGHTS_FILE, "config.json"):
            shutil.copy(os.path.join(args.weights, name), out)
    rules.record_dry_weights(root, common.sha256(os.path.join(out, rules.WEIGHTS_FILE)))


if __name__ == "__main__":
    main()
