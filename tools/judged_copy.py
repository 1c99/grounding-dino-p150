"""Write the code the frozen gate judged: the pinned code files without the licence headers of the public copy.

    python tools/judged_copy.py ../judged

Each file is checked against the sha256 in the code table of docs/GATES.md before anything is written. A missing,
changed or extra header, any other difference, or a module in code/tt_gdino that the table does not list is refused.
The folder, which must be outside this repository and empty or absent, also gets docs/GATES.md unchanged, because the
gate tools read their pins there."""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import licence_headers  # noqa: E402

REPO = os.path.dirname(HERE)
GATES = "docs/GATES.md"


def require(condition, message):
    if not condition:
        raise SystemExit(f"refused: {message}")


def code_pins(repo):
    """{path: sha256} from the `code` rows of the table in docs/GATES.md."""
    pins = {}
    with open(os.path.join(repo, GATES), encoding="utf-8") as fh:
        for line in fh:
            cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
            if len(cells) == 3 and cells[0] == "code":
                pins[cells[1]] = cells[2]
    require(pins, f"{GATES} lists no code file")
    return pins


def read(path):
    require(os.path.isfile(path), f"{path} is missing")
    with open(path, "rb") as fh:
        return fh.read()


def judged_copy(out, repo=REPO):
    """Returns the number of files written that equal their pin."""
    out, top = os.path.realpath(out), os.path.realpath(repo)
    require(os.path.commonpath([out, top]) != top, "the output folder is in the repository; name one like ../judged")
    require(not os.path.exists(out) or (os.path.isdir(out) and not os.listdir(out)), "the output folder is not empty")
    pins = code_pins(repo)
    present = {f"code/tt_gdino/{os.path.basename(p)}" for p in glob.glob(os.path.join(repo, "code/tt_gdino/*.py"))}
    require(not present - set(pins), f"not on the list in {GATES}: {sorted(present - set(pins))}")
    files = {}
    for path, want in pins.items():
        data = read(os.path.join(repo, path))
        if path in licence_headers.DERIVED:
            head = licence_headers.block(path)
            require(data.startswith(head), f"{path}: the licence header is missing or changed")
            data = data[len(head):]
        require(hashlib.sha256(data).hexdigest() == want, f"{path} differs from the pinned file")
        files[path] = data
    count = len(files)
    files[GATES] = read(os.path.join(repo, GATES))
    for path, data in files.items():
        target = os.path.join(out, path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "xb") as fh:
            fh.write(data)
    return count


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="a new or empty folder outside the repository, for example ../judged")
    args = ap.parse_args(argv)
    count = judged_copy(args.out)
    print(f"{count} of {count} code files equal the sha256 in {GATES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
