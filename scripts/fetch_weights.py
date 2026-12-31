"""Download the model files at the pinned revision from IDEA-Research's repository and check each against the sha256
that docs/GATES.md pins.

    python scripts/fetch_weights.py ../grounding-dino-weights

The folder is what scripts/detect.py takes as --weights. It must be outside this repository. Exit 1 if a file differs."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import common  # noqa: E402
import rules  # noqa: E402

REPOSITORY = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0].startswith("-"):
        raise SystemExit("usage: fetch_weights.py ../grounding-dino-weights")
    folder = rules.outside_repo(argv[0])
    pins = rules.pins()["weights"]
    from huggingface_hub import hf_hub_download

    bad = []
    for name, want in pins.items():
        have = common.sha256(hf_hub_download(REPOSITORY, name, revision=REVISION, local_dir=folder))
        print(f"ok {name}" if have == want else f"DIFFERS {name}: sha256 {have}, pinned {want}", flush=True)
        if have != want:
            bad.append(name)
    if bad:
        raise SystemExit(f"refused: {len(bad)} of {len(pins)} files differ from the pins in docs/GATES.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
