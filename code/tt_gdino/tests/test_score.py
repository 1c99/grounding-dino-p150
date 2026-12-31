"""Every way the scorer ends without a verdict says "stopped, incomplete" and exits non-zero."""

import json
import os
import shutil
import subprocess
import sys

import pytest

import common
import rules
import score
from tt_gdino import gate

ENV = {"torch": "x"}
DEVICE_ENV = {"ttnn": "1", "tt_metal_commit": "a"}


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Runs score.main() on a dry run root with the pins, commits and weights taken as good."""
    for name, value in {"commit": lambda: "c", "freeze_commit": lambda: "f", "check_code": lambda pinned: None,
                        "check_private": lambda: None, "check_weights": lambda *a: "w",
                        "check_inputs": lambda *a, **k: list(common.PICTURES), "check_commits": lambda *a: None,
                        "check_dry_weights": lambda *a: None}.items():
        monkeypatch.setattr(rules, name, value)
    monkeypatch.setattr(common, "environment", lambda: ENV)
    monkeypatch.setattr(common, "device_environment", lambda: DEVICE_ENV)
    monkeypatch.setattr(common, "processor", lambda weights: None)
    monkeypatch.setattr(sys, "argv", ["score.py", "--weights", "w", "--inputs", "i", "--dry-run", str(tmp_path)])

    def go():
        with pytest.raises(SystemExit) as stop:
            score.main()
        assert stop.value.code == 1
        out = capsys.readouterr().out
        assert "STOPPED, INCOMPLETE" in out and "PASS" not in out
        return out

    return go


def steps_ran(root, environment=ENV, device_environment=DEVICE_ENV):
    for step, folder, name in (("refs", "refs", "manifest.json"), ("device", "device-1", "device.json")):
        rules.finish(str(root), step, rules.claim(str(root), step), "complete")
        (root / folder).mkdir()
        record = {"dry_run": True, "weights_sha256": "w", "commit": "c",
                  "environment": environment if step == "refs" else device_environment, "complete": True, "files": {}}
        (root / folder / name).write_text(json.dumps(record))


def score_status(root):
    return [e["status"] for e in rules.ledger(str(root)) if e["step"] == "score"]


def test_a_step_that_did_not_run(run, tmp_path):
    out = run()
    assert "have not both run" in out and "0 rows measured" in out and score_status(tmp_path) == []


def test_another_environment_is_refused(run, tmp_path):
    steps_ran(tmp_path, {"torch": "y"})
    assert "not the one the reference step recorded" in run() and score_status(tmp_path) == []


def test_an_exception_loading_inputs_keeps_the_rows_measured(run, tmp_path, monkeypatch):
    steps_ran(tmp_path)

    def load(path):
        if path.endswith("P2.safetensors"):
            raise OSError("cannot read")
        return {"input_ids": score.proposals(score.spatial_shapes(64, 64))[1][:, :3, 0]}

    monkeypatch.setattr(score, "load_file", load)
    out = run()
    assert "cannot read" in out and "26 rows measured" in out and "P1 D3 score_diff NOT-MEASURED" in out
    assert score_status(tmp_path) == ["incomplete"]


def test_an_exception_in_the_processor_after_the_claim(run, tmp_path, monkeypatch):
    steps_ran(tmp_path)

    def broken(weights):
        raise RuntimeError("no tokenizer")

    monkeypatch.setattr(common, "processor", broken)
    assert "no tokenizer" in run() and score_status(tmp_path) == ["incomplete"]


def test_missing_files_end_stopped_and_exit_non_zero(run, tmp_path, monkeypatch):
    steps_ran(tmp_path)
    monkeypatch.setattr(rules, "check_inputs", lambda *a, **k: [])
    out = run()
    assert "78 rows measured" in out and "freeze commit f" in out
    assert json.loads((tmp_path / "report.json").read_text())["freeze_commit"] == "f"


def test_box_lines_print_left_out_and_unmatched():
    found = {"left_out": (1, 0), "unmatched_side": [(0, 0.3)], "unmatched_ref": []}
    row = {"picture": "P1", "row": "D1", "boxes": {"device": found, "yardstick": None}}
    text = "\n".join(score.box_lines(row))
    assert "P1 D1 device: left out 1 of its own, 0 of fp32; unmatched [(0, 0.3)], unmatched fp32 []" in text
    assert "P1 D1 yardstick: no finite detections" in text


def test_another_ttnn_or_tt_metal_is_refused(run, tmp_path):
    steps_ran(tmp_path, device_environment={"ttnn": "1", "tt_metal_commit": "b"})
    assert "not the ones the device step recorded" in run() and score_status(tmp_path) == []


def test_a_bad_argument_ends_stopped(run, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["score.py", "--weights", "w"])
    out = run()
    assert "SystemExit(2)" in out and "0 rows measured" in out


def test_a_failed_import_ends_stopped(tmp_path):
    (tmp_path / "safetensors").mkdir()
    (tmp_path / "safetensors" / "__init__.py").write_text("raise ImportError('planted')")
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{rules.REPO}/code"}
    done = subprocess.run([sys.executable, os.path.join(rules.REPO, "tools", "score.py")], env=env,
                          capture_output=True, text=True)
    assert done.returncode == 1 and "STOPPED, INCOMPLETE" in done.stdout and "planted" in done.stdout


def rows_logged(root):
    return [json.loads(x) for x in (root / "rows.jsonl").read_text().splitlines()]


def test_a_stop_loses_no_scored_row(run, tmp_path, monkeypatch):
    steps_ran(tmp_path)
    real = gate.score_picture

    def stops(*args):
        rows = real(*args)
        yield next(rows)
        yield next(rows)
        assert len(rows_logged(tmp_path)) == 2  # written before the next row is asked for
        raise KeyboardInterrupt

    monkeypatch.setattr(gate, "score_picture", stops)
    monkeypatch.setattr(rules, "check_inputs", lambda *a, **k: [])
    out = run()
    assert "2 rows measured" in out and len(rows_logged(tmp_path)) == 2
    assert score_status(tmp_path) == ["incomplete"] and not (tmp_path / "report.json").exists()


def test_a_box_report_that_throws_is_stopped_and_keeps_every_row(run, tmp_path, monkeypatch):
    steps_ran(tmp_path)

    def broken(side, ref):
        raise ValueError("no boxes to report")

    monkeypatch.setattr(gate, "box_report", broken)
    monkeypatch.setattr(rules, "check_inputs", lambda *a, **k: [])
    monkeypatch.setattr(gate, "overall", lambda verdicts, pictures, complete: "FAIL" if complete else
                        "STOPPED, INCOMPLETE")
    out = run()
    assert "box report failed: ValueError('no boxes to report')" in out and "78 rows measured" in out
    assert len(rows_logged(tmp_path)) == 78 and score_status(tmp_path) == ["incomplete"]


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_the_report_is_written_after_the_ledger_is_complete(run, tmp_path, monkeypatch, verdict):
    steps_ran(tmp_path)
    monkeypatch.setattr(rules, "check_inputs", lambda *a, **k: [])
    monkeypatch.setattr(gate, "overall", lambda *a: verdict)
    real = rules.finish

    def finish(*args):
        assert not (tmp_path / "report.json").exists()
        real(*args)

    monkeypatch.setattr(rules, "finish", finish)
    score.main()
    assert score_status(tmp_path) == ["complete"]
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["verdict"] == verdict and report["ledger"][-1]["status"] == "complete"


@pytest.mark.parametrize("fails", ["finish", "replace"])
def test_no_pass_file_beside_an_incomplete_ledger(tmp_path, monkeypatch, capsys, run, fails):
    steps_ran(tmp_path)
    monkeypatch.setattr(rules, "check_inputs", lambda *a, **k: [])
    monkeypatch.setattr(gate, "overall", lambda *a: "PASS")
    real_finish, real_replace = rules.finish, os.replace

    def finish(root, step, attempt, status, detail=None):
        if status == "complete":
            raise OSError("disk full")
        real_finish(root, step, attempt, status, detail)

    def replace(source, target):
        if target.endswith("report.json"):
            raise OSError("disk full")
        real_replace(source, target)

    monkeypatch.setattr(*((rules, "finish", finish) if fails == "finish" else (os, "replace", replace)))
    with pytest.raises(SystemExit):
        score.main()
    assert "STOPPED, INCOMPLETE" in capsys.readouterr().out and score_status(tmp_path) == ["incomplete"]
    assert not list(tmp_path.glob("report.json*"))


def planted_copy(tmp_path):
    """A second tt_gdino, the same bytes, and a stand-in ttnn so the device tool imports on any host."""
    shutil.copytree(os.path.join(rules.REPO, "code", "tt_gdino"), tmp_path / "tt_gdino")
    (tmp_path / "ttnn.py").write_text(
        "from unittest.mock import MagicMock\n\ndef __getattr__(name):\n    return MagicMock(name=name)\n")
    return tmp_path


@pytest.mark.parametrize("step", ["make_refs.py", "run_device.py", "score.py"])
def test_every_step_refuses_a_planted_copy(tmp_path, step):
    env = {**os.environ, "PYTHONPATH": str(planted_copy(tmp_path))}
    done = subprocess.run([sys.executable, os.path.join(rules.REPO, "tools", step), "--weights", "w", "--inputs", "i",
                           "--dry-run", str(tmp_path / "root")], env=env, capture_output=True, text=True)
    said = done.stdout + done.stderr
    assert done.returncode == 1 and "is not the file of this repo" in said, said
    assert not (tmp_path / "root").exists()


@pytest.mark.parametrize("step", ["make_refs", "run_device"])
def test_a_dry_run_step_checks_the_dry_weights(tmp_path, step):
    """In a child process: the stand-in ttnn must not stay in this one."""
    (tmp_path / "ttnn.py").write_text(
        "from unittest.mock import MagicMock\n\ndef __getattr__(name):\n    return MagicMock(name=name)\n")
    code = f"""
import sys, common, rules, {step}
rules.commit = lambda: "c"
common.environment = lambda: {{}}
rules.check_code = rules.check_inputs = lambda *a, **k: None
rules.check_weights = lambda *a: "w"
sys.argv = ["{step}", "--weights", "w", "--inputs", "i", "--dry-run", {str(tmp_path / "root")!r}]
{step}.main()
"""
    paths = [str(tmp_path), *(os.path.join(rules.REPO, p) for p in ("code", "tools"))]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "TT_METAL_OPERATION_TIMEOUT_SECONDS": "30"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 1 and "no record in the run root" in done.stderr, done.stderr
    assert rules.ledger(str(tmp_path / "root")) == []
