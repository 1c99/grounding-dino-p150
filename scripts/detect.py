"""Find the things named in a text prompt in one picture, on the card.

    python scripts/detect.py ../picture.jpg "a cat. a sofa." --weights ../grounding-dino-weights --draw ../boxes.png

stdout holds one JSON object and nothing else; everything the libraries print goes to stderr. Boxes are x0, y0, x1, y1
in pixels of the picture, after its EXIF rotation. The picture is resized to 640 x 480 whatever its shape, the size the
frozen gate compared, and the gate's thresholds are used (0.25 for boxes and for text). The prompt is a list of things,
each ending with a full stop.

The model code, processor and post-processing are those the gate ran. This script was not part of any gate run.

The picture, the weights folder and the --draw file must be outside this repository. The script takes the card lock
itself (do not wrap it in flock) and exits 75 when the card is busy."""

import argparse
import contextlib
import fcntl
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
for sub in ("code", "tools"):
    sys.path.insert(0, str(REPO / sub))

import common  # noqa: E402
import rules  # noqa: E402

HEIGHT, WIDTH = 480, 640
THRESHOLD = TEXT_THRESHOLD = 0.25
CARD_BUSY = 75


def claim_stdout():
    """A stream to the real stdout. Descriptor 1 is stderr from here to the end of the process, so that what a library
    prints or has buffered (tt-metal writes to it directly) cannot mix with the JSON."""
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    return out


@contextlib.contextmanager
def card_lock():
    with open(Path.home() / ".p150.lock", "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("card busy", file=sys.stderr)
            raise SystemExit(CARD_BUSY) from None
        yield


def drawing_modules():
    try:
        from PIL import ImageDraw, ImageFont
    except ImportError as error:
        raise SystemExit(f"refused: --draw needs Pillow's ImageDraw and ImageFont, not available: {error}") from None
    return ImageDraw, ImageFont


def draw_path(path):
    path = rules.outside_repo(path)
    rules.require(path.lower().endswith(".png"), "--draw takes a .png file, for example ../boxes.png")
    rules.require(not os.path.exists(path), f"{path} exists; --draw does not overwrite")
    rules.require(os.path.isdir(os.path.dirname(path)), f"the folder of {path} does not exist")
    return path


def load_picture(path):
    from PIL import Image, ImageOps

    path = rules.outside_repo(path)
    rules.require(os.path.isfile(path), f"no such picture: {path}")
    try:
        return ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except OSError as error:
        raise SystemExit(f"refused: not a readable picture: {error}") from None


def inputs_of(processor, picture, prompt):
    """The processor call of the gate (tools/common.py, make_inputs)."""
    out = processor(images=picture, text=prompt, size={"height": HEIGHT, "width": WIDTH}, return_tensors="pt")
    inputs = {k: out[k].contiguous() for k in common.INPUT_KEYS}
    limit = 256  # the text columns of the class logits
    rules.require(inputs["input_ids"].shape[1] <= limit, f"the prompt is longer than {limit} tokens")
    return inputs


def result_of(processor, output, input_ids, size):
    """The JSON object: the gate's post-processing, with the boxes scaled to the picture."""
    width, height = size
    found = processor.post_process_grounded_object_detection(
        SimpleNamespace(logits=output["logits"], pred_boxes=output["pred_boxes"]), input_ids,
        threshold=THRESHOLD, text_threshold=TEXT_THRESHOLD, target_sizes=[(height, width)])[0]
    detections = [{"label": label, "score": float(score), "box": [float(v) for v in box]}
                  for label, score, box in zip(found["text_labels"], found["scores"], found["boxes"])]
    return {"width": width, "height": height, "detections": detections}


def draw(picture, result, path, modules):
    ImageDraw, ImageFont = modules
    image = picture.copy()
    pen, font = ImageDraw.Draw(image), ImageFont.load_default(size=max(14, image.width // 50))
    line = max(2, image.width // 300)
    for found in result["detections"]:
        x0, y0, x1, y1 = found["box"]
        pen.rectangle([x0, y0, max(x0, x1), max(y0, y1)], outline=(255, 0, 0), width=line)
        pen.text((x0 + line, y0 + line), f"{found['label']} {found['score']:.2f}", fill=(255, 0, 0), font=font)
    with open(path, "xb") as fh:
        image.save(fh, format="PNG")


def run_on_card(model, inputs):
    """One forward of the port on the card, from a folder outside every tt-metal checkout (kernels are looked up in the
    working directory first)."""
    before = os.getcwd()
    with tempfile.TemporaryDirectory() as cwd:
        os.chdir(cwd)
        try:
            import ttnn

            from tt_gdino.model import TTGroundingDino

            device = ttnn.open_device(device_id=0)
            try:
                return TTGroundingDino(device, model)(inputs)
            finally:
                ttnn.close_device(device)
        finally:
            os.chdir(before)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("picture", help="one picture outside the repository, for example ../picture.jpg")
    ap.add_argument("prompt", help='what to find, each thing ending with a full stop: "a cat. a sofa."')
    ap.add_argument("--weights", required=True, help="the folder scripts/fetch_weights.py filled")
    ap.add_argument("--draw", metavar="OUT.png", help="also write the picture with its boxes, for example ../boxes.png")
    args = ap.parse_args(argv)
    prompt = args.prompt.strip()
    rules.require(prompt.endswith("."), 'the prompt must end with a full stop, for example "a cat."')
    weights = rules.outside_repo(args.weights)
    target = draw_path(args.draw) if args.draw else None
    modules = drawing_modules() if target else None
    picture = load_picture(args.picture)
    with card_lock():
        out = claim_stdout()
        rules.check_weights(weights, rules.pins(), False)
        processor = common.processor(weights)
        inputs = inputs_of(processor, picture, prompt)
        from tt_gdino import reference

        output = run_on_card(reference.load_model(weights), inputs)
    result = result_of(processor, output, inputs["input_ids"], picture.size)
    if target:
        draw(picture, result, target, modules)
    out.write(json.dumps(result) + "\n")
    out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
