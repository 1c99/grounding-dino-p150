# Grounding DINO tiny on the p150a: accuracy gate

First committed 2026-12-31 16:08 KST (ee3aac4), revised the same day after two freeze seats (both ISSUES)
and once more after their re-check, each time before any reference output of a real picture and before real weights
were on the card. It holds no measured
accuracy value. From the freeze on, no row, bound, floor, threshold, picture, prompt, seed or pinned file changes; the
first result stays on record; a FAIL is reported as a FAIL. Rule and floors are those of the v2 gates (`K = 1.5`).
The code that states the rows is `code/tt_gdino/gate.py`; where this text and that file could differ, this text rules
and the difference is reported.

## 1. What is compared

- **Original (`ref_fp32`):** transformers `GroundingDinoForObjectDetection` 5.12.1, weights
  `IDEA-Research/grounding-dino-tiny` at revision `a2bb814dd30d776dcf7e30523b00659f4f141c71` (model.safetensors sha256
  `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`), float32, on the test PC's CPU, torch
  2.11.0+cpu, 4 threads, with `MKL_CBWR=AVX2,STRICT ATEN_CPU_CAPABILITY=avx2 ONEDNN_MAX_CPU_ISA=AVX2`. (The general v2
  environment uses 8 threads; this port uses 4 because the machine is shared. `tools/common.py` refuses another setting.)
- **Yardstick (`ref_bf16`):** the same code and weights with the model and the pixel values cast to `torch.bfloat16`,
  same CPU and settings, outputs cast to float32 for scoring. Checked on random weights before this commit: torch runs
  grid_sample, group_norm and conv2d in bfloat16, but the model's own code does not run cast as it is, so this is **our
  definition** where it differs:
  - *grid_sample:* the model hands a bfloat16 map and a float32 grid to it (its reference points are float32), which
    torch refuses. Both operands go to float32, the op runs in float32, the result is rounded to bfloat16 once
    (`reference.fp32_grid_sample`). The grid is not rounded, which keeps this yardstick the stricter of the two choices.
  - *float32 tensors built by the model's code and fed to bfloat16 weights:* rounded to bfloat16 at the module's input
    (on random weights only `model.decoder.reference_points_head.layers.0`; the manifest lists the modules per picture).
- **Yardstick fed the original's proposals (`ref_bf16_forced`):** `ref_bf16` again, with the model's own top-900
  choice replaced by the 900 proposal indices of `ref_fp32` (`reference.forced_selection`). It is the yardstick of
  rows F.
- **Device (`dev`, and `forced` when fed `ref_fp32`'s indices):** the port at one commit (section 5), profile
  `accurate`, on the p150a, tt-metal `18b718f8`. Weights and matmul
  operands bfloat16 (the BERT word table too), residual streams float32, HiFi4 with fp32 dest accumulation, deformable
  attention by `ttnn.experimental.fused_msda_from_offsets` with float32 reference points (its own arithmetic is bfloat16).
- **Done on the host, not on the card:** the processor (resize, normalise, tokenise); the rearrangement of the pixels
  into 4 x 4 patches (the patch convolution itself is a matmul on the card); constant tables (position embeddings,
  attention masks, window masks, reference grids); **the choice of the top 900 proposals and the gather of their boxes**
  (scores and box deltas are computed on the card); **adding the card's box deltas to the proposal logits, in float32,
  before that gather**; padding the class logits to 256 columns; post-processing. No model block runs on the host.
- All three get the **same** `pixel_values`, `input_ids`, `token_type_ids` and `attention_mask`, made once by the
  processor at the pinned revision and stored (section 2). Post-processing is transformers'
  `post_process_grounded_object_detection(threshold=0.25, text_threshold=0.25, target_sizes=[(480, 640)])` for all.

## 2. Inputs

Three CC0 pictures from Wikimedia Commons, one prompt each, batch 1. Each is read with PIL (EXIF orientation applied,
RGB), cropped where the table says (left, top, right, bottom), and given to
`processor(images, text, size={"height": 480, "width": 640})` (`tools/make_inputs.py`).

| id | file | private_picture | crop | prompt | picture sha256 | stored tensors sha256 |
|---|---|---|---|---|---|---|
| P1 | `P1_Peak_District_Sheep_field_2.JPG` | false | none | `a sheep.` | `49b24bdc3b904165a720b721c095a91c5117cd57499661cf3d719bfea273b964` | `336601f4a45c306b4c7ddc8beafb74369c54fbdddfc557fe0beed20b868f2a95` |
| P2 | `P2_Track_behind_parked_cars_west_of_zebra.jpg` | **true** | none | `a car. a bicycle.` | `2e3d653d307614365b665e2e74ecb2da61b4e28f686f61da4749a0621f7a9246` | `f9ddc480783be36914682ab76d66691fe205b558bbaa8026d578ba19c6ff3f72` |
| P3 | `P3_shaved_cat.jpg` | false | 212, 0, 2747, 1901 | `a cat. a sofa.` | `515b0be2432b25790b8b1309a5c173cf133429f5da80ba5e22915b92126b9e0b` | `d7e7fe95ef2cb5555c112b327a5e551dcfb643efcd5f5d1f9c282fbab6f1c8db` |

**P2 shows a readable number plate (`private_picture: true`).** It is used in the comparison only. **Private data:** the
picture, `P2.safetensors` (its `pixel_values` are the resized picture), every P2 tap file of the references and the
device (`P2_fp32`, `P2_bf16`, `P2_bf16_forced`, `P2_dev`, `P2_forced` `.safetensors`) and any image made from them.
None goes into the repo, onto a public page, into a README or into a package. The writers put these files outside the
repo (`tools/rules.py`). The scorer refuses if git tracks a file with a path component that starts with `P2` (any
case) or any tensor or picture file (`.safetensors`, `.pt`, `.npz`, `.npy`, `.jpg`, `.jpeg`, `.png`, `.gif`, `.bmp`,
`.webp`, `.tif`, `.tiff`), and if any commit reachable from HEAD ever added such a `P2` file.

**Admission** (run before this commit, float32 CPU, box count only): a picture is admitted if `ref_fp32` returns between
1 and 50 boxes. P1 returned 3, P2 2, P3 2. All three are admitted; none was replaced.

## 3. Rows (26 rows x 3 pictures = 78 rows)

Rows S and D compare the free-running device (it chooses its own 900 proposals) with `ref_fp32`; `e_ref` is the same
metric of `ref_bf16` against `ref_fp32`. PASS iff `d_dev <= 1.5 * e_ref + floor`. For similarity and agreement
`d = max(0, 1 - value)`; for abs_unitless `d = value`. A value that is not a finite number has no `d` (never zero).

| row | what | type | floor |
|---|---|---|---|
| S1 `vision_in` | encoder input, vision tokens (backbone + projection), S x 256 | PCC, similarity | 1e-5 |
| S2 `text_in` | encoder input, text tokens (BERT + projection), T x 256 | PCC, similarity | 1e-5 |
| S3 `enc_vision` | encoder output, vision tokens | PCC, similarity | 1e-5 |
| S4 `enc_text` | encoder output, text tokens | PCC, similarity | 1e-5 |
| S5 `enc_score` | per-proposal maximum class logit (the top-900 input), valid proposals only | PCC, similarity | 1e-5 |
| S6 `topk_overlap` | share of the 900 selected proposal indices that `ref_fp32` also selected | overlap, agreement | 1e-3 |
| S7.1 to S7.6 `dec_logits_l` | class logits after decoder layer l, over the proposals both sides selected (aligned by proposal index), real text columns only | PCC, similarity | 1e-5 |
| S8 `boxes_raw` | final `pred_boxes` (cx, cy, w, h in [0, 1]) over the shared proposals | mean absolute difference, abs_unitless | 2e-3 |
| D1 `box_match` | boxes after post-processing paired one to one, greedily by IoU, highest first, only IoU >= 0.5 and the same phrase text; `2 * pairs / (n_side + n_ref)` | agreement | 1e-3 |
| D2 `matched_iou` | `1 - mean IoU` over the pairs of D1 | abs_unitless | 2e-3 |
| D3 `score_diff` | mean absolute score difference over the pairs of D1 | abs_unitless | 2e-3 |

**Rows F, the decoder's arithmetic:** F7.1 to F7.6, F8, FD1, FD2 and FD3 are S7.1 to S7.6, S8, D1, D2 and D3 with
both sides fed `ref_fp32`'s 900 proposal indices: the device's third forward against `ref_fp32`, with `ref_bf16_forced`
against `ref_fp32` as `e_ref`. Same types and floors. They are gated.

- **Chance rule (S7.1 to S7.6 and S8 only):** the row's chance distance is the same metric of `ref_fp32` against
  `ref_fp32` with its query order permuted (all 900 queries, `torch.randperm(900)` of a generator seeded with
  `20261231`). A row whose bound reaches its chance distance (`bound >= chance`) and whose `d_dev` is within the bound
  is printed **"cannot fail"** and leaves the scored count. A row whose `d_dev` exceeds its bound is a FAIL whatever the
  chance distance.
- **Near-threshold boxes:** pairs are formed over all boxes; then a box whose score is at or below 0.26 (within 0.01 of
  the 0.25 threshold) is left out of the D and FD rows on the side where it appears, together with its partner. The
  same rule applies to the yardsticks. Left-out boxes are counted and printed.
- **Non-finite values:** before any metric, every element of every tensor read back from the card at a tap (the saved
  ones and the intermediate ones: all encoder scores, box deltas, refined box logits, pre-sigmoid box logits, Swin
  stages, decoder states) and of every saved reference tensor is checked. The one exception: in the class logits
  (`logits`, `dec_logits_l`) the columns past the prompt's tokens must be exactly `-inf`. Any other non-finite element of
  a device forward **FAILs every row that reads that forward** (rows S and D read forward 1, rows F forward 3). A
  non-finite element in a reference tensor makes the rows that use that tensor **INCONCLUSIVE**, never PASS. A NaN
  distance is FAIL on the device side and INCONCLUSIVE on the yardstick side. Tensors that never leave the card (for
  example the decoder's angle, sin and cos) are not read back; a non-finite value there is seen only through the
  read-back tensors that follow it, and an op that drops a NaN, such as a max or a top-k, can hide it.
- **Missing values:** a yardstick value that cannot be computed (no shared proposal, no pair) makes the row
  **INCONCLUSIVE**, whatever the device did. Otherwise a device value that cannot be computed is a FAIL.
- **No NO-DATA rows.** NO-DATA would need a recorded `not_computable` or the same computation named per row in advance;
  no reference of this gate is recorded `not_computable` and no row is named. Equal bytes of the float32 and bfloat16
  outputs give `e_ref = 0`, and the bound is then the floor alone.
- **Reported, never gated:** the unmatched boxes of each side with their coordinates and scores; whether two device runs give equal
  bytes; time per forward.

## 4. Verdict

PASS iff no row is FAIL or INCONCLUSIVE, all 78 rows are present, and **at most 8 rows are not scored** (not scored =
"cannot fail" or INCONCLUSIVE; NO-DATA cannot occur). Otherwise FAIL, with every row printed (`d_dev`, `e_ref`, bound,
chance distance, verdict). The count is written as "n of 78 rows pass".

**"Stopped, incomplete"** replaces PASS and FAIL, and is never a PASS, when a reference or device step did not complete
(Python exception, timeout kill, out-of-memory kill, partial output, a card hang without a completed retry), a file a row
needs is missing, a metric throws, or the box report of a D row throws. Every measured row is still printed with its own
verdict. The same holds when the scorer itself is stopped (a failed import or argument, a step that did not run, a
refused rule, an exception while loading inputs, the processor or a picture): it prints the reason and the rows measured
so far and exits non-zero. A stop before the score claim takes no score; after the claim the ledger entry for "score"
says incomplete and there is no second score.

Each row is appended to `rows.jsonl` in the run root and printed as it is scored. The ledger entry for "score" is
"complete" only for PASS or FAIL, otherwise "incomplete"; `report.json` is written after the entry is finished, to a
temporary file that is then renamed.

## 5. Procedure

All outputs live in one run root on the test PC, outside the repo: `~/data/grounding-dino-p150/gate-run/`. Its ledger
(`ledger.json`) records each step's start, end and status; a second reference, device or score step is refused whatever
the arguments, and after the score step nothing runs. No rerun, and no swap of pictures, prompts, references or device
outputs, after any result has been seen. (`--dry-run <folder>` is for random weights only: it uses its own run root and
refuses the pinned weights.)

**Known limits.** The ledger guards one run root under one HOME. The process rules cover the rest: one HOME, the run
root is never deleted, and a dry run uses only the random weights its own tool made (`tools/make_dry_weights.py`
records that file's sha256 and every step refuses any other in a dry run).

**Modules.** The reference, device and score steps refuse unless every loaded module of `tt_gdino` and of `tools/` is
this repo's own file (real path), so the pinned files of section 7 are the ones that run.

1. The freeze commit. The stored tensors of section 2 exist; no reference output and no device output of a real picture
   does.
2. `tools/make_refs.py` **once**, on the test PC's CPU: float32, bfloat16, bfloat16 forced; a manifest with the sha256 of
   every file, the code commit and the environment.
3. `tools/run_device.py` **once**, under the card lock, from a folder outside any tt-metal checkout, with
   `TT_METAL_OPERATION_TIMEOUT_SECONDS=30` set. Per picture it runs **three forwards**: forward 1 chooses its own
   proposals and is scored (rows S and D); forward 2 repeats forward 1 and is not scored (equal bytes and time only);
   forward 3 is fed `ref_fp32`'s 900 indices and is scored (rows F).
   **A hung card** (the recorded exception says `potential hang detected` or `is hung`): one reset (`tt-smi -r 0`) and
   one retry (`--retry-after-hang`), both in the ledger; the retry's files are the scored ones. Any other incomplete
   device step admits no second run. A complete step admits no rerun.
4. `tools/score.py` **once**, in the CPU environment of section 1; commit the report. No precision setting, threshold or block placement is changed
   afterwards to turn a FAIL into a PASS; a later fix needs fresh pictures.

**Commits.** The reference, device and score steps each need a clean tree and record their commit and the freeze
commit (the last commit that changed this file). Between the reference
commit and the device commit, and between each of them and the scoring commit, only these files may differ: `README.md`,
`docs/dev/probe_msda_1.json`, `tools/dev_check.py`, `tools/probe_msda.py`. This file is not on
the list. The scorer refuses when the rule fails.

## 6. Known before the freeze (development, random weights; no real weights, no accuracy claim)

- The decoder gives query number k the k-th learned query embedding, and k is the proposal's rank by score. Two
  proposals with nearly equal scores that swap rank get different embeddings, so their decoder outputs differ by more
  than rounding. This happens to the bfloat16 CPU yardstick as well as to the device, and rows S7 and S8 include it:
  they align by proposal index, as written above. The chance rule says when such a row carries no information, and rows
  F show the arithmetic alone.
- Only 7 boxes are expected from the three pictures (section 2), so D1 and FD1 move in large steps.

## 7. Pins

The scorer checks every row of this table and the stored-tensor column of section 2; the reference and device steps
check the inputs, the weights and the code before loading. A file with another sha256 is refused. The code rows are
every file of this repo that the reference, device or score step runs or imports; the tests are not pinned. The scorer
also refuses an environment that differs from the one the reference manifest records, and a ttnn version or tt-metal
commit (at `TT_METAL_HOME`) that differs from the one the device record holds.

| kind | file | sha256 |
|---|---|---|
| weights | `model.safetensors` | `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` |
| weights | `config.json` | `eec82c5ab66e16df12a9a212e68ac011779927c2536cf9078658e35d85f0c67a` |
| weights | `preprocessor_config.json` | `8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60` |
| weights | `special_tokens_map.json` | `b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3` |
| weights | `tokenizer.json` | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| weights | `vocab.txt` | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |
| weights | `tokenizer_config.json` | `d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56` |
| weights | `added_tokens.json` | `909e96cb32d92ce728a01bc99850cbba26196d74115c17ebeb019275412588f2` |
| code | `code/tt_gdino/__init__.py` | `55fa34297c5e9f2a67dcf5094595772f24bd1652844a9fefb38d103fb10d2355` |
| code | `code/tt_gdino/bert.py` | `33426fdca2d656144dc92f3f2b53e096bf494f08bb4264f4a3c95478da4367a8` |
| code | `code/tt_gdino/decoder.py` | `f94428129060f54452ba2a28ccb9322a3942d1fbb6292f998ceb80d75c8b6610` |
| code | `code/tt_gdino/encoder.py` | `431bca537eddb5ed03b5e7d3eaec06da475dc0b1aab3164b1ba7af9658d025cd` |
| code | `code/tt_gdino/gate.py` | `11a72495237734427734b0911257fe08189c5fcdf3c25f394914120506162f3d` |
| code | `code/tt_gdino/heads.py` | `07de75fe66033b829ca810318fc9bf5841274bd01484a48072b4e7eb07c6d0c6` |
| code | `code/tt_gdino/levels.py` | `8923007198233a956671046c24a3dffadf5c8ad6bc211737d73f8553be91bec0` |
| code | `code/tt_gdino/model.py` | `887e593c57446a5ab4eab84062ed9c7de2f98c9300afb82241f8d3480665eaec` |
| code | `code/tt_gdino/msda.py` | `bdd1d7643fd16419d7e4ad70716ceee9300680d41ae9b23369696e3f329817d9` |
| code | `code/tt_gdino/neck.py` | `7c157076967592e97a18eee553d56ef262219ad56bb21b364a1a5d1c591d3381` |
| code | `code/tt_gdino/ops.py` | `50fa070bb9f33607c01a61602f7c52d662c0e762e8ebbde041d6bf2cef8db0a7` |
| code | `code/tt_gdino/reference.py` | `a8c6ba1154cee9c2cc34cc6b1572b0b3ba3173a994ff2ca99d639cacdf65393e` |
| code | `code/tt_gdino/swin.py` | `ffbc8d068451c3344f31d3f67c0c014642e99e319d7909abcab0285690836ff8` |
| code | `tools/common.py` | `87c6281eedac11aada505bcca64d2b277f43db3701ad6b7c94b2a6bfdcb8415a` |
| code | `tools/make_inputs.py` | `94dd69b7b32afe4f62d8818e8785bb425c5ab322aa362e161b47bc285cc78961` |
| code | `tools/make_refs.py` | `53aa64c9afef3bc08588386ddf93a0bcd411a07a14d34c5853dddacb655dc3b6` |
| code | `tools/rules.py` | `208b8d320ddb01e9367b3b2b5ee8e74755f78c3c2fb8e2813e2820934954acb2` |
| code | `tools/run_device.py` | `8256523667d0c8b4ab5707bfeb63791b4337c16616efbd710379a6f0d007bb87` |
| code | `tools/score.py` | `34f70b556b166b84cb31dd87caaec440375b3fbc1fcc5466ed342fd858145f21` |

## 8. What this gate does not show

Three pictures at 480 x 640 and batch 1: the device against the original on these inputs, not detection quality on a
benchmark (no COCO or LVIS number), not the default 800-pixel size, not other prompts.
