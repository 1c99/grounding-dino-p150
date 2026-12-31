**Research use only. Not a medical device. Not for diagnosis or treatment.**

# Grounding DINO tiny on Tenstorrent p150a

**Research use only.** Unofficial: not affiliated with or endorsed by Tenstorrent or IDEA-Research.

**Frozen gate: FAIL, 77 of 78 rows pass.** The failed row is `D3 score_diff` on picture P1: the mean absolute score
difference of the matched boxes, the card against fp32 on the CPU, is 0.00740 where the bound is 0.00626 (1.18 x the
bound; bfloat16 on the CPU: 0.00284). The record is
[`evidence/gate-2026-12-31/report.json`, lines 318 to 325](evidence/gate-2026-12-31/report.json#L318-L325), and
[`RESULT.md`](evidence/gate-2026-12-31/RESULT.md). The cause is not known.

**What the other 77 rows cover:** on three pictures at 480 x 640, the card against fp32 on the CPU, with bfloat16 on the
CPU as the yardstick: the encoder's inputs and outputs, the choice of the 900 proposals, the class logits of each of the
six decoder layers, the boxes, and the detections after post-processing (paired boxes, their overlap and score
differences). The decoder, box and detection rows ran a second time with the card fed the CPU's proposals. No device
tensor read back held a non-finite value, and the repeated forward gave equal bytes on all three pictures. This is
agreement with the original model on these inputs, not detection quality on a benchmark: [docs/GATES.md](docs/GATES.md).

**Weights are not included.** You download them from IDEA-Research's repository, and the script checks each file's
sha256.

The judged code is this code without the licence headers; tools/judged_copy.py restores it byte for byte and checks the sha256.

## What it is

[IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) (revision `a2bb814d`) is
an open-vocabulary object detector: it takes a picture and a text prompt and returns boxes for the things the prompt
names. Here it runs on one Tenstorrent Blackhole p150a: the Swin-T backbone, the BERT text encoder, the feature
enhancer and the decoder run on the card. The host does the picture and text preprocessing, the constant tables, the
choice of the top 900 proposals and the post-processing. One picture at a time. No server.

## Quickstart

You need a p150a and [tt-metal](https://github.com/tenstorrent/tt-metal) at `18b718f8`, built, with its `python_env`.

```bash
git clone https://github.com/1c99/grounding-dino-p150 && cd grounding-dino-p150
export TT_METAL_HOME=/path/to/tt-metal TT_DISPATCH_CORE_TYPE=worker TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING
source "$TT_METAL_HOME/python_env/bin/activate"
python -c "import PIL, transformers; print(transformers.__version__)"  # 5.12.1

python scripts/fetch_weights.py ../grounding-dino-weights
python scripts/detect.py ../picture.jpg "a cat. a sofa." --weights ../grounding-dino-weights
python scripts/detect.py ../picture.jpg "a cat. a sofa." --weights ../grounding-dino-weights --draw ../boxes.png
```

Every input and output path in these lines is outside the clone (`../`); the two scripts refuse paths inside it.

`detect.py` prints one JSON object on stdout and nothing else: the picture's `width` and `height`, and `detections`, each
with a `label`, a `score` and a `box` (`x0, y0, x1, y1` in pixels of the picture, after its EXIF rotation). What the
libraries print goes to stderr.

- The prompt is a list of things, each ending with a full stop: `"a cat. a sofa."`.
- The picture is resized to 640 x 480 whatever its shape, the size the gate compared. The thresholds are the gate's
  (0.25 for boxes and for text).
- `--draw ../OUT.png` also writes the picture with its boxes. It does not overwrite a file.
- The script takes the card lock itself and exits 75 when the card is busy.

**What was not checked.** `detect.py` and `fetch_weights.py` were not part of any gate run. On 2027-01-01 the lines
above ran once from a clean clone on the test PC, on one public-domain development picture with the prompt
`"a dog. a couch."`, with the weights already downloaded. The host tests of `detect.py` use a stand-in for the card.

## The gate and the judged code

The rules, pictures and pinned files were frozen before the real weights were on the card (before that, only the number
of boxes fp32 returns on the CPU had been read, to admit the pictures): [docs/GATES.md](docs/GATES.md); details and
commits in [docs/DETAILS.md](docs/DETAILS.md).

Ten files derived from Hugging Face transformers carry a licence header in this repository, so their sha256 differ from
the ones the gate pins, and the gate tools refuse to run here as they are. To get the judged files:

```bash
python tools/judged_copy.py ../judged
```

The gate tools are unchanged and are run from that copy, after `git init` and one commit there (they require a clean
tree).

## Pictures of the gate

No picture is in this repository. Two of the three gate pictures, from Wikimedia Commons:

- P1: [File:Peak District Sheep field 2.JPG](https://commons.wikimedia.org/wiki/File:Peak_District_Sheep_field_2.JPG),
  by PookieFugglestein, CC0.
- P3: [File:털 민 고양이 shaved cat.jpg](https://commons.wikimedia.org/wiki/File:%ED%84%B8_%EB%AF%BC_%EA%B3%A0%EC%96%91%EC%9D%B4_shaved_cat.jpg),
  by Bangja, CC0.

The third gate picture is listed in docs/GATES.md. It isn't shown or linked here because a number plate can be read in it.

## Host tests

On any machine with Python 3.11 or later and git, no card and no weights:

```bash
pip install -e ".[test]" && python -m pytest -q -m "not device"
```

## Licences and credits

- Code here: Apache-2.0 ([LICENSE](LICENSE)). Parts are derived from Hugging Face transformers; see [NOTICE](NOTICE).
- Model: not included. IDEA-Research/grounding-dino-tiny, Apache-2.0 per its model card.
- Grounding DINO: S. Liu et al., "Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object
  Detection", [arXiv:2303.05499](https://arxiv.org/abs/2303.05499).
