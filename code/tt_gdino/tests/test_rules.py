"""The run rules of docs/GATES.md: pins, the ledger, private data."""

import os
import subprocess
import sys
import types

import pytest

import common
import judged_copy
import licence_headers
import rules


def test_gates_md_pins_the_files_that_are_here(tmp_path, monkeypatch):
    pinned = rules.pins()
    with open(os.path.join(rules.REPO, "code", "tt_gdino", "model.py"), "rb") as fh:
        public = fh.read().startswith(licence_headers.BEGIN.encode())
    if public:  # the public copy: the pins hold for the files without their licence headers
        assert judged_copy.judged_copy(tmp_path / "judged") == len(pinned["code"])
        monkeypatch.setattr(rules, "REPO", str(tmp_path / "judged"))
    rules.check_code(pinned)
    assert sorted(pinned["inputs"]) == sorted(common.PICTURES)
    assert rules.WEIGHTS_FILE in pinned["weights"] and len(pinned["weights"]) == 8
    assert all(len(v) == 64 for table in pinned.values() for v in table.values())


def test_gates_md_names_the_files_that_may_change():
    text = open(rules.GATES).read()
    assert all(f"`{name}`" in text for name in rules.MAY_CHANGE)
    assert not set(rules.MAY_CHANGE) & set(rules.PINNED)


def test_wrong_input_and_weights_are_refused(tmp_path):
    for pic in common.PICTURES:
        (tmp_path / f"{pic}.safetensors").write_bytes(b"x")
    with pytest.raises(SystemExit, match="not the pinned input"):
        rules.check_inputs(tmp_path, rules.pins())
    (tmp_path / rules.WEIGHTS_FILE).write_bytes(b"random")
    with pytest.raises(SystemExit, match="not the pinned one|No such"):
        (tmp_path / "config.json").write_bytes(b"{}")
        rules.check_weights(tmp_path, {"weights": {rules.WEIGHTS_FILE: "0" * 64}}, False)
    real = {"weights": {rules.WEIGHTS_FILE: common.sha256(tmp_path / rules.WEIGHTS_FILE)}}
    with pytest.raises(SystemExit, match="does not take the real weights"):
        rules.check_weights(tmp_path, real, True)


def test_each_step_runs_once(tmp_path):
    root = str(tmp_path)
    assert rules.claim(root, "refs") == 1
    with pytest.raises(SystemExit, match="already run"):
        rules.claim(root, "refs")
    rules.claim(root, "device")
    rules.claim(root, "score")
    for step in ("device", "score"):
        with pytest.raises(SystemExit):
            rules.claim(root, step)


def test_one_retry_only_after_a_recorded_card_hang(tmp_path):
    root = str(tmp_path)
    rules.claim(root, "device")
    with pytest.raises(SystemExit):  # killed: still "started"
        rules.claim(root, "device", retry_after_hang=True)
    rules.finish(root, "device", 1, rules.status_of(RuntimeError("TIMEOUT: potential hang detected")))
    with pytest.raises(SystemExit):
        rules.claim(root, "device")
    assert rules.claim(root, "device", retry_after_hang=True) == 2
    rules.finish(root, "device", 2, rules.status_of(RuntimeError("NOC0 is hung")))
    with pytest.raises(SystemExit):
        rules.claim(root, "device", retry_after_hang=True)


def test_an_exception_is_not_a_hang(tmp_path):
    rules.claim(str(tmp_path), "device")
    rules.finish(str(tmp_path), "device", 1, rules.status_of(MemoryError()))
    with pytest.raises(SystemExit):
        rules.claim(str(tmp_path), "device", retry_after_hang=True)


def test_private_and_tensor_names():
    for name in ("P2.safetensors", "docs/P2_dev.safetensors", "a/P2_Track.JPG", "x.npy", "p2_crop.png",
                 "P2-notes.txt", "P2/file.txt", "docs/p2_x", "P2.x", "a.gif", "a.BMP", "a.webp", "a.tif", "a.tiff"):
        assert rules.PRIVATE.search(name), name
    for name in ("docs/GATES.md", "code/tt_gdino/gate.py", "docs/dev/probe_msda_1.json", "P1-notes.txt", "xP2.txt"):
        assert not rules.PRIVATE.search(name), name
    with pytest.raises(SystemExit, match="is in the repo"):
        rules.outside_repo(rules.REPO + "/eval")


def test_a_p2_file_in_history_is_refused(tmp_path):
    def git(*args):
        who = ("-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false")
        subprocess.run(["git", "-C", str(tmp_path), *who, *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "P1-notes.txt").write_text("x")
    git("add", "-A")
    git("commit", "-qm", "one")
    rules.check_private(str(tmp_path))
    (tmp_path / "P2-notes.txt").write_text("y")
    git("add", "-A")
    git("commit", "-qm", "two")
    git("rm", "-q", "P2-notes.txt")
    git("commit", "-qm", "three")
    with pytest.raises(SystemExit, match="added a P2 file"):
        rules.check_private(str(tmp_path))


def test_every_file_a_step_imports_is_pinned():
    for name in ("code/tt_gdino/model.py", "code/tt_gdino/__init__.py", "tools/run_device.py", "tools/make_inputs.py"):
        assert name in rules.PINNED
    assert len(rules.PINNED) == 19 and not any("tests" in name for name in rules.PINNED)


def test_dry_weights_are_those_the_tool_recorded(tmp_path):
    root = str(tmp_path)
    with pytest.raises(SystemExit, match="no record"):
        rules.check_dry_weights(root, "a")
    rules.record_dry_weights(root, "a")
    rules.check_dry_weights(root, "a")
    with pytest.raises(SystemExit, match="not the random weights"):
        rules.check_dry_weights(root, "b")
    with pytest.raises(FileExistsError):
        rules.record_dry_weights(root, "b")


def test_loaded_modules_must_be_this_repos_files(monkeypatch, tmp_path):
    rules.check_modules()
    for name in ("common", "tt_gdino", "tt_gdino.gate"):
        for file in (str(tmp_path / "gate.py"), None):
            planted = types.ModuleType(name)
            planted.__file__ = file
            with monkeypatch.context() as m:
                m.setitem(sys.modules, name, planted)
                with pytest.raises(SystemExit, match="not the file of this repo"):
                    rules.check_modules()


def test_the_device_environment_names_ttnn_and_the_tt_metal_commit(monkeypatch):
    monkeypatch.setenv("TT_METAL_HOME", rules.REPO)
    monkeypatch.setattr(common.importlib.metadata, "version", lambda name: f"{name}-1")
    monkeypatch.setattr(common.subprocess, "check_output", lambda args, **k: f"head of {args[2]}\n")
    assert common.device_environment() == {"ttnn": "ttnn-1", "tt_metal_commit": f"head of {rules.REPO}"}
