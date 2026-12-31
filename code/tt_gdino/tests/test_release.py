"""The release files on the host: licence headers and the judged copy, the two scripts (no card, no download) and the
README's quickstart lines."""

import fcntl
import glob
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
import types

import pytest
import torch

import common
import judged_copy
import licence_headers
import rules

REPO = rules.REPO
sys.path.insert(0, os.path.join(REPO, "scripts"))

import detect  # noqa: E402
import fetch_weights  # noqa: E402

PINS = judged_copy.code_pins(REPO)


def read(*parts):
    with open(os.path.join(REPO, *parts), "rb") as fh:
        return fh.read()


@pytest.fixture
def public_tree(tmp_path):
    """This repository's code with the headers of the public copy, whichever of the two copies the test runs in."""
    tree = tmp_path / "tree"
    for pattern in ("code/tt_gdino/*.py", "tools/*.py", "docs/GATES.md"):
        for source in glob.glob(os.path.join(REPO, pattern)):
            target = tree / os.path.relpath(source, REPO)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, target)
    for path in licence_headers.DERIVED:
        data, head = (tree / path).read_bytes(), licence_headers.block(path)
        (tree / path).write_bytes(data[len(head):] if data.startswith(head) else data)
    licence_headers.add(str(tree))
    return tree


def test_ten_files_get_a_block_and_nothing_else_changes(public_tree):
    assert len(licence_headers.DERIVED) == 10 and set(licence_headers.DERIVED) <= set(PINS)
    for path in licence_headers.DERIVED:
        block = licence_headers.block(path).decode().splitlines()
        assert block[0] == licence_headers.BEGIN and block[-1] == licence_headers.END
        assert all(line.startswith("#") and len(line) <= 120 for line in block)
        assert (public_tree / path).read_bytes().startswith(licence_headers.block(path))
    with pytest.raises(SystemExit, match="already has a header"):
        licence_headers.add(str(public_tree))


def test_the_judged_copy_is_the_nineteen_pinned_files(public_tree, tmp_path):
    out = tmp_path / "judged"
    assert judged_copy.judged_copy(out, str(public_tree)) == 19 == len(PINS)
    written = {os.path.relpath(os.path.join(d, f), out) for d, _, files in os.walk(out) for f in files}
    assert written == set(PINS) | {"docs/GATES.md"}
    for path, want in PINS.items():
        assert common.sha256(out / path) == want


@pytest.mark.parametrize("path", ["code/tt_gdino/bert.py", "code/tt_gdino/gate.py", "tools/score.py"])
def test_one_changed_byte_is_refused(public_tree, tmp_path, path):
    data = bytearray((public_tree / path).read_bytes())
    data[-2] ^= 1
    (public_tree / path).write_bytes(bytes(data))
    with pytest.raises(SystemExit, match="differs from the pinned file"):
        judged_copy.judged_copy(tmp_path / "judged", str(public_tree))
    assert not (tmp_path / "judged").exists()


@pytest.mark.parametrize("path", ["code/tt_gdino/model.py", "code/tt_gdino/ops.py", "tools/common.py"])
def test_a_stray_header_line_is_refused(public_tree, tmp_path, path):
    data = (public_tree / path).read_bytes()
    head = licence_headers.block(path) if path in licence_headers.DERIVED else b""
    (public_tree / path).write_bytes(head + licence_headers.END.encode() + b"\n" + data[len(head):])
    with pytest.raises(SystemExit, match="differs from the pinned file"):
        judged_copy.judged_copy(tmp_path / "judged", str(public_tree))


@pytest.mark.parametrize("change", ["missing", "edited"])
def test_a_missing_or_edited_header_is_refused(public_tree, tmp_path, change):
    path = public_tree / "code/tt_gdino/swin.py"
    data = path.read_bytes()
    head = licence_headers.block("code/tt_gdino/swin.py")
    path.write_bytes(data[len(head):] if change == "missing" else data.replace(b"Microsoft", b"Somebody"))
    with pytest.raises(SystemExit, match="header is missing or changed"):
        judged_copy.judged_copy(tmp_path / "judged", str(public_tree))


def test_an_unlisted_module_or_a_bad_folder_is_refused(public_tree, tmp_path):
    with pytest.raises(SystemExit, match="in the repository"):
        judged_copy.judged_copy(public_tree / "judged", str(public_tree))
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        judged_copy.judged_copy(tmp_path / "full", str(public_tree))
    (public_tree / "code/tt_gdino/extra.py").write_text("")
    with pytest.raises(SystemExit, match="not on the list"):
        judged_copy.judged_copy(tmp_path / "judged", str(public_tree))


def test_the_gate_tools_accept_the_judged_copy_after_one_commit(public_tree, tmp_path):
    out = tmp_path / "judged"
    judged_copy.judged_copy(out, str(public_tree))
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "judged"]):
        subprocess.run(["git", "-C", str(out), "-c", "user.name=t", "-c", "user.email=t", *args], check=True)
    code = ("import rules\n"
            "from tt_gdino import gate\n"
            "rules.check_modules(); rules.check_code(rules.pins()); rules.check_private()\n"
            "assert rules.commit() == rules.freeze_commit()\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(out / "code"), str(out / "tools")]),
           "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """An empty stand-in for the clone as the working directory, a home of its own for the card lock."""
    repo = tmp_path / "checkout"
    (repo / "tools").mkdir(parents=True)
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    pins = rules.pins()
    monkeypatch.setattr(rules, "pins", lambda path=None: pins)
    monkeypatch.setattr(rules, "REPO", str(repo))
    monkeypatch.chdir(repo)
    return repo


def picture_at(path, size=(400, 200)):
    from PIL import Image

    Image.new("RGB", size, (0, 0, 0)).save(path)
    return str(path)


def test_fetch_takes_the_pinned_files_only_and_checks_them(checkout, monkeypatch, capsys):
    import huggingface_hub

    names, asked = list(rules.pins()["weights"]), []

    def download(repository, name, revision, local_dir):
        asked.append((repository, name, revision))
        os.makedirs(local_dir, exist_ok=True)
        path = os.path.join(local_dir, name)
        with open(path, "w") as fh:
            fh.write(name)
        return path

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    with pytest.raises(SystemExit, match="8 of 8 files differ"):
        fetch_weights.main(["../weights"])
    assert asked == [(fetch_weights.REPOSITORY, n, fetch_weights.REVISION) for n in names] and len(names) == 8
    good = {"weights": {n: common.sha256(checkout.parent / "weights" / n) for n in names}}
    monkeypatch.setattr(rules, "pins", lambda path=None: good)
    capsys.readouterr()
    assert fetch_weights.main(["../weights"]) == 0
    assert capsys.readouterr().out == "".join(f"ok {n}\n" for n in names)


def test_fetch_refuses_a_folder_in_the_repository_and_other_arguments(checkout):
    with pytest.raises(SystemExit, match="is in the repo"):
        fetch_weights.main(["weights"])
    for argv in ([], ["a", "b"], ["--force"]):
        with pytest.raises(SystemExit, match="usage"):
            fetch_weights.main(argv)


def test_the_pinned_revision_is_the_gates():
    assert fetch_weights.REVISION.encode() in read("docs", "GATES.md")
    assert fetch_weights.REPOSITORY.encode() in read("docs", "GATES.md")


class CardTouched(Exception):
    pass


@pytest.fixture
def no_card(monkeypatch):
    def touched(*args):
        raise CardTouched

    monkeypatch.setattr(detect, "card_lock", touched)
    monkeypatch.setattr(detect, "run_on_card", touched)


def argv(picture="../p.png", prompt="a cat.", weights="../weights", more=()):
    return [picture, prompt, "--weights", weights, *more]


def test_detect_refuses_before_the_card(checkout, no_card):
    picture_at("../p.png")
    picture_at("inside.png")
    picture_at("../taken.png")
    with open("../text.jpg", "w") as fh:
        fh.write("not a picture")
    refused = {
        "is in the repo": [argv(picture="inside.png"), argv(weights="weights"), argv(more=["--draw", "boxes.png"])],
        "end with a full stop": [argv(prompt="a cat"), argv(prompt="  ")],
        "takes a .png": [argv(more=["--draw", "../boxes.jpg"])],
        "does not overwrite": [argv(more=["--draw", "../taken.png"]), argv(more=["--draw", "../p.png"])],
        "does not exist": [argv(more=["--draw", "../none/boxes.png"])],
        "no such picture": [argv(picture="../none.png")],
        "not a readable picture": [argv(picture="../text.jpg")],
    }
    for why, calls in refused.items():
        for call in calls:
            with pytest.raises(SystemExit, match=why):
                detect.main(call)
    with pytest.raises(CardTouched):  # the control: good arguments do reach the card
        detect.main(argv())


def test_draw_without_the_drawing_modules_says_so(checkout, no_card, monkeypatch):
    import PIL

    picture_at("../p.png")
    monkeypatch.delattr(PIL, "ImageDraw", raising=False)
    monkeypatch.setitem(sys.modules, "PIL.ImageDraw", None)
    with pytest.raises(SystemExit, match="--draw needs Pillow"):
        detect.main(argv(more=["--draw", "../boxes.png"]))


def test_detect_exits_75_when_the_card_is_busy(checkout, monkeypatch, capsys):
    picture_at("../p.png")
    monkeypatch.setattr(detect, "run_on_card", lambda *a: pytest.fail("ran on a busy card"))
    with open(os.path.expanduser("~/.p150.lock"), "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        with pytest.raises(SystemExit) as stop:
            detect.main(argv())
    assert stop.value.code == 75 and capsys.readouterr().out == ""


def tiny_processor(folder):
    """transformers' own processor over a vocabulary of a few words."""
    from transformers import BertTokenizer, GroundingDinoImageProcessor, GroundingDinoProcessor

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", "?", "a", "cat", "sofa"]
    vocab = folder / "vocab.txt"
    vocab.write_text("\n".join(words) + "\n")
    return GroundingDinoProcessor(GroundingDinoImageProcessor(), BertTokenizer(vocab=str(vocab)))


def one_cat(inputs):
    """A card output with one query on the prompt's second word, in the gate's shapes."""
    tokens = inputs["input_ids"].shape[1]
    logits = torch.full((1, 900, 256), float("-inf"))
    logits[..., :tokens] = -20.0
    logits[0, 7, 2] = 3.0
    boxes = torch.full((1, 900, 4), 0.1)
    boxes[0, 7] = torch.tensor([0.5, 0.5, 0.5, 0.25])
    return {"logits": logits, "pred_boxes": boxes}


@pytest.fixture
def fake_card(checkout, monkeypatch, tmp_path):
    from tt_gdino import reference

    processor, out, seen = tiny_processor(tmp_path), io.StringIO(), {}

    def on_card(model, inputs):
        seen.update(inputs)
        return one_cat(inputs)

    monkeypatch.setattr(rules, "check_weights", lambda *a: "w")
    monkeypatch.setattr(common, "processor", lambda weights: processor)
    monkeypatch.setattr(reference, "load_model", lambda weights: None)
    monkeypatch.setattr(detect, "run_on_card", on_card)
    monkeypatch.setattr(detect, "claim_stdout", lambda: out)
    return types.SimpleNamespace(out=out, seen=seen)


def test_detect_prints_one_json_object_in_picture_pixels_and_draws(fake_card):
    from PIL import Image

    picture_at("../p.png")
    before = common.sha256("../p.png")
    assert detect.main(argv(more=["--draw", "../boxes.png"])) == 0
    assert fake_card.seen["pixel_values"].shape == (1, 3, 480, 640) and set(fake_card.seen) == set(common.INPUT_KEYS)
    text = fake_card.out.getvalue()
    assert text.count("\n") == 1
    result = json.loads(text)
    assert set(result) == {"width", "height", "detections"} and (result["width"], result["height"]) == (400, 200)
    (found,) = result["detections"]
    assert set(found) == {"label", "score", "box"} and found["label"] == "cat"
    assert found["box"] == pytest.approx([100, 75, 300, 125]) and found["score"] == pytest.approx(0.9526, abs=1e-3)
    assert common.sha256("../p.png") == before
    assert Image.open("../boxes.png").getpixel((100, 100)) == (255, 0, 0)


def test_stdout_holds_only_what_is_written_to_the_claimed_stream(tmp_path):
    """Libraries that write to descriptor 1, also through a C buffer, end up on stderr."""
    code = f"""
import ctypes, os, sys
sys.path.insert(0, {os.path.join(REPO, "scripts")!r})
import detect
out = detect.claim_stdout()
print("python noise")
os.write(1, b"descriptor noise\\n")
ctypes.CDLL(None).printf(b"c noise\\n")
out.write("{{}}\\n")
out.flush()
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout == "{}\n"
    assert all(word in done.stderr for word in ("python noise", "descriptor noise", "c noise"))


def test_the_card_run_is_outside_the_checkout_and_closes_the_device(checkout, monkeypatch):
    calls = []
    ttnn = types.SimpleNamespace(open_device=lambda device_id: calls.append("open") or "device",
                                 close_device=lambda device: calls.append("close"))

    def port(device, model):
        def forward(inputs):
            calls.append(os.getcwd())
            raise RuntimeError("boom")

        return forward

    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setitem(sys.modules, "tt_gdino.model", types.SimpleNamespace(TTGroundingDino=port))
    with pytest.raises(RuntimeError, match="boom"):
        detect.run_on_card(None, {})
    assert calls[0] == "open" and calls[2] == "close"
    assert os.path.realpath(calls[1]) != str(checkout.resolve()) and os.getcwd() == str(checkout.resolve())


def quickstart():
    section = read("README.md").decode().split("\n## Quickstart\n", 1)[1].split("\n## ", 1)[0]
    return re.search(r"^```bash\n(.*?)^```", section, re.MULTILINE | re.DOTALL)[1].splitlines()


def command(script):
    return [shlex.split(line, comments=True)[2:] for line in quickstart() if line.startswith(f"python {script} ")]


def test_the_readme_lines_pass_the_scripts_own_rules(checkout, fake_card, monkeypatch):
    import huggingface_hub

    class Downloading(Exception):
        pass

    def download(*args, **kwargs):
        raise Downloading

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    (fetch,) = command("scripts/fetch_weights.py")
    with pytest.raises(Downloading):  # past every path rule, at the first file
        fetch_weights.main(fetch)
    runs = command("scripts/detect.py")
    assert len(runs) == 2 and "--draw" in runs[1]
    picture_at("../picture.jpg")
    for run in runs:
        assert detect.main(run) == 0
        paths = [run[0], run[run.index("--weights") + 1], *([run[run.index("--draw") + 1]] if "--draw" in run else [])]
        assert paths[1] == fetch[0] and all(p.startswith("../") for p in paths)
    assert os.path.isfile("../boxes.png")


def test_every_example_path_is_outside_the_clone():
    export = [line for line in quickstart() if line.startswith("export ")]
    for setting in ("TT_METAL_HOME=", "TT_DISPATCH_CORE_TYPE=worker", "TT_LOGGER_LEVEL=error", "LOGURU_LEVEL=WARNING"):
        assert setting in export[0]
    texts = ["\n".join(re.findall(r"^```bash\n(.*?)^```", read("README.md").decode(), re.MULTILINE | re.DOTALL))]
    texts += [read(*p).decode() for p in (("scripts", "detect.py"), ("scripts", "fetch_weights.py"),
                                          ("tools", "judged_copy.py"))]
    pattern = r"(?<![\w./-])[\w./-]*(?:\.jpg|\.png|grounding-dino-weights)\b|(?<=tools/judged_copy\.py )[./]\S+"
    for text in texts:
        for name in re.findall(pattern, text):
            assert name.startswith("../") or name in ("OUT.png", ".png"), name


def test_version_is_the_pyprojects_and_the_changelogs():
    version = tomllib.loads(read("pyproject.toml").decode())["project"]["version"]
    released = re.findall(r"^## \[(\d+\.\d+\.\d+)\]", read("CHANGELOG.md").decode(), re.MULTILINE)
    assert released[0] == version and b"__version__" not in read("code", "tt_gdino", "__init__.py")


def test_the_verdict_sentence_and_the_headers_are_in_the_readme_and_notice():
    readme, notice = read("README.md").decode(), read("NOTICE").decode()
    assert ("The judged code is this code without the licence headers; tools/judged_copy.py restores it byte for byte "
            "and checks the sha256.") in readme
    for _, copyrights in licence_headers.SOURCES.values():
        assert all(line in notice for line in copyrights)
