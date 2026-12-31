# Details: the gate, the judged code and the logs

Commit ids on this page are those of the development repository. The public repository starts with one commit.

## Gate file

| gate file | sha256 | frozen (KST) | frozen at, recorded in | earlier frozen versions |
| --- | --- | --- | --- | --- |
| [`GATES.md`](GATES.md) | `1f788a8bfb72a726317a18af0d3baf5c334801bfe9c26cdf3e025fd257ff2244` | 2026-12-31 17:13 | `12ed480e`, `3e291f3` | none, so none was stopped |

The gate was written while the weights were used for private testing only; this release ships no weights.

The reference, device and score steps each ran once, at `3e291f3`; the result was committed at `b142edd`
([`../evidence/gate-2026-12-31/`](../evidence/gate-2026-12-31/RESULT.md)). The freeze record itself stays in the
development record and is not in this repository. The device log stays on the test PC because it names a folder of that
PC; [`RESULT.md`](../evidence/gate-2026-12-31/RESULT.md) gives its sha256.

## The judged code

The gate pins 19 code files by sha256 ([`GATES.md`](GATES.md), section 7). Ten of them are derived from Hugging Face
transformers and carry a licence header here that the development files do not have:
`code/tt_gdino/{model,encoder,decoder,heads,neck,levels,reference,msda,swin,bert}.py`. Nothing else in them differs.
`tools/judged_copy.py ../judged` removes exactly those headers, checks all 19 files against the pinned sha256, and
writes them with `docs/GATES.md` into the folder you name. In that folder, `git init` and one commit give the clean tree
the unchanged gate tools ask for. `scripts/`, `tools/judged_copy.py` and `tools/licence_headers.py` are not pinned and
were not part of the gate. The host test of the pins checks the judged copy instead of the files as they are.

## Which checkpoint, and training data

Upstream lists O365, GoldG and Cap4M as training data for its GroundingDINO-T checkpoint. We did not check the terms of
those datasets. As to which checkpoint the Hub weights are, we take the Hub's tiny model to be this checkpoint, from its name and Swin-T backbone; the Hub's model card does not say it.

## A tt-metal compiler warning

The gate ran with `TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING`, the levels in the README. Its device log holds one
warning, from tt-metal's kernel build of its own `fused_msda` compute kernel at `18b718f8`:

```
warning: 'void ckernel::sfpu::copy_dest_value(uint, uint, uint) [with bool APPROXIMATION_MODE = false; int ITERATIONS = 8; uint = long unsigned int]' is deprecated: Use copy_dest_value<DataFormat, APPROXIMATION_MODE, ITERATIONS> instead [-Wdeprecated-declarations]
```

It says that tt-metal's own code calls an older form of one of its functions.

## Speed

No speed number is given. The gate's device record holds the time of one repeated forward per picture with tensors read
back for the checks, which is not a timing of the model.
