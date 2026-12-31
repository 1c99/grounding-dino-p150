"""The run rules of docs/GATES.md in code: pinned files, commits, the run ledger, private data."""

from __future__ import annotations

import fcntl
import glob
import json
import os
import re
import subprocess
import sys
import time

import common

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATES = os.path.join(REPO, "docs", "GATES.md")
RUN_ROOT = os.path.expanduser("~/data/grounding-dino-p150/gate-run")
WEIGHTS_FILE = "model.safetensors"
# the only files that may differ between the reference commit, the device commit and the scoring commit
MAY_CHANGE = ("README.md", "docs/dev/probe_msda_1.json", "tools/dev_check.py", "tools/probe_msda.py")
# every file of this repo that the reference, device or score step runs or imports
PINNED = (*sorted(os.path.relpath(p, REPO) for p in glob.glob(os.path.join(REPO, "code", "tt_gdino", "*.py"))),
          "tools/common.py", "tools/make_inputs.py", "tools/make_refs.py", "tools/rules.py", "tools/run_device.py",
          "tools/score.py")
DRY_WEIGHTS = "dry_weights.json"
HANG = ("potential hang detected", "is hung")
P2_NAME = re.compile(r"(^|/)P2", re.IGNORECASE)
PRIVATE = re.compile(rf"{P2_NAME.pattern}|\.(safetensors|pt|npz|npy|jpe?g|png|gif|bmp|webp|tiff?)$", re.IGNORECASE)


def require(condition, message):
    if not condition:
        raise SystemExit(f"refused: {message}")


def pins(path=GATES):
    """{"inputs": {picture: sha256}, "weights": {file: sha256}, "code": {path: sha256}} from the tables of GATES.md."""
    out = {"inputs": {}, "weights": {}, "code": {}}
    for line in open(path):
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if cells[0] in common.PICTURES:
            out["inputs"][cells[0]] = cells[-1]
        elif cells[0] in ("weights", "code") and len(cells) == 3:
            out[cells[0]][cells[1]] = cells[2]
    return out


def check_code(pinned):
    require(sorted(pinned["code"]) == sorted(PINNED), "GATES.md does not pin the listed code files")
    for name, want in pinned["code"].items():
        require(common.sha256(os.path.join(REPO, name)) == want, f"{name} is not the pinned file")


def check_modules():
    """Refuses when a loaded module of tt_gdino or of tools/ is not this repo's own file."""
    repo = os.path.realpath(REPO)
    tools = {os.path.basename(p)[:-3] for p in glob.glob(os.path.join(repo, "tools", "*.py"))}
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] == "tt_gdino":
            stem = os.path.join(repo, "code", *name.split("."))
        elif name in tools:
            stem = os.path.join(repo, "tools", name)
        else:
            continue
        file = getattr(module, "__file__", None)
        require(file and os.path.realpath(file) in (f"{stem}.py", os.path.join(stem, "__init__.py")),
                f"module {name} is not the file of this repo: {file}")


def check_inputs(folder, pinned, must_exist=True):
    """Refuses a stored input that is not the pinned one; returns the pictures whose file is there."""
    require(sorted(pinned["inputs"]) == sorted(common.PICTURES), "GATES.md does not pin every input")
    present = []
    for pic, want in pinned["inputs"].items():
        path = os.path.join(folder, f"{pic}.safetensors")
        if os.path.exists(path):
            require(common.sha256(path) == want, f"{pic}.safetensors is not the pinned input")
            present.append(pic)
        else:
            require(not must_exist, f"{pic}.safetensors is missing")
    return present


def check_weights(folder, pinned, dry_run):
    """The model file's sha256. A dry run takes any weights but the pinned ones; a real run only the pinned files."""
    require(WEIGHTS_FILE in pinned["weights"], "GATES.md does not pin the weights")
    have = common.sha256(os.path.join(folder, WEIGHTS_FILE))
    if dry_run:
        require(have != pinned["weights"][WEIGHTS_FILE], "a dry run does not take the real weights")
        return have
    for name, want in pinned["weights"].items():
        require(common.sha256(os.path.join(folder, name)) == want, f"weights file {name} is not the pinned one")
    return have


def git(*args, repo=REPO):
    return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()


def commit():
    require(not git("status", "--porcelain"), "the tree is not clean")
    return git("rev-parse", "HEAD")


def freeze_commit():
    """The last commit that changed docs/GATES.md."""
    return git("log", "-1", "--format=%H", "HEAD", "--", "docs/GATES.md")


def check_commits(older, newer):
    changed = git("diff", "--name-only", "--no-renames", older, newer).split("\n")
    wrong = sorted(set(changed) - set(MAY_CHANGE) - {""})
    require(not wrong, f"files that may not change differ between {older[:12]} and {newer[:12]}: {wrong}")


def check_private(repo=REPO):
    tracked = [p for p in git("ls-files", "-z", repo=repo).split("\0") if PRIVATE.search(p)]
    require(not tracked, f"git tracks private or tensor files: {tracked}")
    added = git("log", "-m", "--no-renames", "--diff-filter=A", "--name-only", "--format=", "-z", "HEAD", repo=repo)
    past = sorted({p.lstrip("\n") for p in added.split("\0") if P2_NAME.search(p.lstrip("\n"))})
    require(not past, f"a commit reachable from HEAD added a P2 file: {past}")


def record_dry_weights(root, sha):
    """Written by the tool that makes a dry run's random weights, once per run root."""
    with open(os.path.join(root, DRY_WEIGHTS), "x") as f:
        json.dump({WEIGHTS_FILE: sha}, f)


def check_dry_weights(root, sha):
    path = os.path.join(root, DRY_WEIGHTS)
    require(os.path.exists(path), "a dry run needs the random weights its own tool made: no record in the run root")
    with open(path) as f:
        require(json.load(f).get(WEIGHTS_FILE) == sha, "these are not the random weights the dry-run tool made")


def outside_repo(path):
    path = os.path.realpath(path)
    require(os.path.commonpath([path, os.path.realpath(REPO)]) != os.path.realpath(REPO), f"{path} is in the repo")
    return path


def run_root(dry_run):
    """The one folder of the real runs; a dry run names its own."""
    root = outside_repo(dry_run or RUN_ROOT)
    require(not dry_run or root != os.path.realpath(RUN_ROOT), "a dry run cannot use the real run root")
    os.makedirs(root, exist_ok=True)
    return root


def write_json(path, value):
    with open(path + ".partial", "w") as f:
        json.dump(value, f, indent=1)
    os.replace(path + ".partial", path)


def ledger(root):
    path = os.path.join(root, "ledger.json")
    return json.load(open(path)) if os.path.exists(path) else []


def _edit(root, change):
    with open(os.path.join(root, "ledger.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = ledger(root)
        result = change(entries)
        write_json(os.path.join(root, "ledger.json"), entries)
    return result


def claim(root, step, retry_after_hang=False):
    """Takes the one run of a step ("refs", "device", "score"); returns the attempt number. The only second attempt:
    the device step, when the first one recorded a card hang."""

    def change(entries):
        steps = [e["step"] for e in entries]
        before = [e for e in entries if e["step"] == step]
        require(step == "score" or "score" not in steps, "the score has been taken: no further run")
        if retry_after_hang:
            require(step == "device" and len(before) == 1 and before[0]["status"] == "card hang",
                    "a retry is allowed once, for the device step, after a recorded card hang")
        else:
            require(not before, f"the {step} step has already run")
        entries.append({"step": step, "attempt": len(before) + 1, "status": "started", "detail": None,
                        "start": time.strftime("%Y-%m-%d %H:%M:%S %z"), "end": None})
        return len(before) + 1

    return _edit(root, change)


def finish(root, step, attempt, status, detail=None):
    def change(entries):
        entry = next(e for e in entries if e["step"] == step and e["attempt"] == attempt)
        entry.update(status=status, detail=detail, end=time.strftime("%Y-%m-%d %H:%M:%S %z"))

    _edit(root, change)


def status_of(error):
    return "card hang" if any(mark in str(error) for mark in HANG) else "exception"
