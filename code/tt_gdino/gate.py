"""The rows of docs/GATES.md: metrics of one side against the float32 CPU reference, and the v2 verdict rule.

A side is a dict of the taps of one picture (tensors) plus "detections": {"boxes" (n,4) xyxy pixels, "scores" (n),
"labels" [str]} from transformers' post-processing."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

K = 1.5
FLOORS = {"similarity": 1e-5, "agreement": 1e-3, "abs_unitless": 2e-3}
NEAR = 0.26  # a detection scored at or below this (threshold 0.25 plus 0.01) is left out of D1 to D3
DECODER_LAYERS = 6
MAX_NOT_SCORED = 8
CHANCE_SEED = 20261231
PCC_TAPS = ("vision_in", "text_in", "enc_vision", "enc_text")


class Row(NamedTuple):
    row: str
    name: str
    kind: str
    run: str  # "free": the port chooses its 900 proposals; "forced": both sides are fed ref_fp32's
    taps: tuple  # the saved tensors the metric depends on


def _rows():
    picked = ("topk", "enc_score")
    layers = range(1, DECODER_LAYERS + 1)
    after = [
        *((f"7.{i}", f"dec_logits_{i}", "similarity", (f"dec_logits_{i}",)) for i in layers),
        ("8", "boxes_raw", "abs_unitless", ("pred_boxes",)),
    ]
    final = [
        ("D1", "box_match", "agreement", ("logits", "pred_boxes")),
        ("D2", "matched_iou", "abs_unitless", ("logits", "pred_boxes")),
        ("D3", "score_diff", "abs_unitless", ("logits", "pred_boxes")),
    ]
    free = [
        *((f"S{n}", tap, "similarity", (tap,)) for n, tap in enumerate(PCC_TAPS, 1)),
        ("S5", "enc_score", "similarity", ("enc_score",)),
        ("S6", "topk_overlap", "agreement", picked),
        *((f"S{n}", name, kind, taps + picked) for n, name, kind, taps in after),
        *((row, name, kind, taps + picked) for row, name, kind, taps in final),
    ]
    forced = [
        *((f"F{n}", name, kind, taps + picked) for n, name, kind, taps in after),
        *((f"F{row}", name, kind, taps + picked) for row, name, kind, taps in final),
    ]
    return tuple(Row(r, n, k, "free", t) for r, n, k, t in free) + tuple(
        Row(r, n, k, "forced", t) for r, n, k, t in forced)


ROWS = _rows()
# the free-running decoder rows: each gets a chance distance, and a bound that reaches it "cannot fail"
CHANCE_ROWS = tuple(r.row for r in ROWS if r.row.startswith("S7.") or r.row == "S8")


def bad_taps(taps, text_len):
    """Names of the tensors with a non-finite element. The one exception: in the class logits the padding columns
    (text_len and above) must be exactly -inf."""
    bad = []
    for name, value in taps.items():
        if name == "logits" or name.startswith("dec_logits_"):
            ok = bool(torch.isfinite(value[..., :text_len]).all()) and bool((value[..., text_len:] == -math.inf).all())
        else:
            ok = bool(torch.isfinite(value).all())
        if not ok:
            bad.append(name)
    return bad


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def shared_rows(side_idx, ref_idx):
    """Rows of both sides for the proposals both selected, in the reference's query order."""
    where = {int(p): i for i, p in enumerate(side_idx)}
    pairs = [(where[int(p)], j) for j, p in enumerate(ref_idx) if int(p) in where]
    return [a for a, _ in pairs], [b for _, b in pairs]


def iou(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = (a[:, 2:] - a[:, :2]).prod(-1)[:, None] + (b[:, 2:] - b[:, :2]).prod(-1)[None]
    return inter / (area - inter)


def _unmatched(found, used):
    """(index, score, [x1, y1, x2, y2]) of every box without a pair."""
    return [(i, float(s), found["boxes"][i].tolist()) for i, s in enumerate(found["scores"]) if i not in used]


def match(side, ref):
    """Greedy one-to-one pairs by IoU (>= 0.5, same phrase), near-threshold boxes and their partners left out."""
    n, m = len(side["scores"]), len(ref["scores"])
    pairs, used_a, used_b = [], set(), set()
    if n and m:
        table = iou(side["boxes"].double(), ref["boxes"].double())
        order = sorted(((float(table[i, j]), i, j) for i in range(n) for j in range(m) if table[i, j] >= 0.5),
                       key=lambda t: -t[0])
        for value, i, j in order:
            if i not in used_a and j not in used_b and side["labels"][i] == ref["labels"][j]:
                used_a.add(i)
                used_b.add(j)
                pairs.append((i, j, value))
    near_a = {i for i in range(n) if float(side["scores"][i]) <= NEAR}
    near_b = {j for j in range(m) if float(ref["scores"][j]) <= NEAR}
    out_a, out_b = set(near_a), set(near_b)
    kept = []
    for i, j, value in pairs:
        if i in near_a or j in near_b:
            out_a.add(i)
            out_b.add(j)
        else:
            kept.append((i, j, value))
    return {"pairs": kept, "n_side": n - len(out_a), "n_ref": m - len(out_b),
            "left_out": (len(out_a), len(out_b)),
            "unmatched_side": _unmatched(side, used_a),
            "unmatched_ref": _unmatched(ref, used_b)}


def metric(name, side, ref, valid, text_len):
    """The value of one row's metric: None when there is nothing to compare, NaN when a number cannot be had.
    valid: (S,) bool of the usable proposals."""
    if name in PCC_TAPS:
        return pcc(side[name], ref[name])
    if name == "enc_score":
        return pcc(side[name].flatten()[valid], ref[name].flatten()[valid])
    if name in ("box_match", "matched_iou", "score_diff"):
        return _detection_metric(name, side["detections"], ref["detections"])
    a, b = side["topk"].flatten().tolist(), ref["topk"].flatten().tolist()
    if name == "topk_overlap":
        return len(set(a) & set(b)) / len(a)
    ra, rb = shared_rows(a, b)
    if not ra:
        return None
    if name == "boxes_raw":
        return float((side["pred_boxes"][0, ra] - ref["pred_boxes"][0, rb]).abs().mean())
    return pcc(side[name][0, ra, :text_len], ref[name][0, rb, :text_len])


def _detection_metric(name, side, ref):
    if not all(bool(torch.isfinite(d[k]).all()) for d in (side, ref) for k in ("boxes", "scores")):
        return math.nan
    d = match(side, ref)
    if name == "box_match":
        total = d["n_side"] + d["n_ref"]
        return 2 * len(d["pairs"]) / total if total else None
    if not d["pairs"]:
        return None
    if name == "matched_iou":
        return 1 - sum(v for _, _, v in d["pairs"]) / len(d["pairs"])
    return sum(abs(float(side["scores"][i]) - float(ref["scores"][j])) for i, j, _ in d["pairs"]) / len(d["pairs"])


def distance(kind, value):
    """NaN for a value that is missing or not finite; a number is never made out of it."""
    if value is None or not math.isfinite(value):
        return math.nan
    return value if kind == "abs_unitless" else max(0.0, 1 - value)


def chance_distance(row, ref, text_len):
    """The row's distance between ref_fp32 and itself with its query order permuted by CHANCE_SEED."""
    name = "pred_boxes" if row.name == "boxes_raw" else row.name
    values = ref[name][0]
    perm = torch.randperm(values.shape[0], generator=torch.Generator().manual_seed(CHANCE_SEED))
    if row.name == "boxes_raw":
        return distance(row.kind, float((values[perm] - values).abs().mean()))
    return distance(row.kind, pcc(values[perm, :text_len], values[:, :text_len]))


def verdict(kind, dev_value, bf16_value, chance=None):
    """(verdict, d_dev, e_ref, bound). chance: the row's chance distance, for the rows that have one."""
    d_dev, e_ref = distance(kind, dev_value), distance(kind, bf16_value)
    bound = K * e_ref + FLOORS[kind]
    if bf16_value is None:  # no pair or no shared proposal in the yardstick: nothing to judge the device by
        return "INCONCLUSIVE", d_dev, e_ref, bound
    if math.isnan(d_dev):
        return "FAIL", d_dev, e_ref, bound
    if math.isnan(e_ref) or (chance is not None and math.isnan(chance)):
        return "INCONCLUSIVE", d_dev, e_ref, bound
    if d_dev > bound:
        return "FAIL", d_dev, e_ref, bound
    return ("cannot fail" if chance is not None and bound >= chance else "PASS"), d_dev, e_ref, bound


def box_report(side, ref):
    """Left-out counts and unmatched boxes (with scores) of both sides of one D comparison, None without both sides'
    finite detections."""
    found = [s.get("detections") if s else None for s in (side, ref)]
    if None in found or not all(bool(torch.isfinite(d[k]).all()) for d in found for k in ("boxes", "scores")):
        return None
    pairs = match(*found)
    return {k: pairs[k] for k in ("left_out", "unmatched_side", "unmatched_ref")}


def no_value_cause(row, bf16_run):
    if row.name in ("box_match", "matched_iou", "score_diff"):
        return f"ref_{bf16_run} and ref_fp32 keep no box pair on this picture"
    return f"ref_{bf16_run} shares no proposal with ref_fp32"


def score_picture(sides, recorded_bad, valid, text_len):
    """Yields every row of one picture, one by one. sides: {"fp32", "bf16", "bf16_forced", "dev", "forced": tensors by tap name (plus
    "detections") or None when the file is missing}. recorded_bad: {run: taps the device step saw as non-finite}.
    A box report that throws leaves the row's verdict and sets "box_error": the run is then stopped, incomplete."""
    bad = {run: list(recorded_bad.get(run, ())) for run in sides}
    for run, side in sides.items():
        if side is not None:
            bad[run] += bad_taps({k: v for k, v in side.items() if k != "detections"}, text_len)
    for row in ROWS:
        dev_run, bf16_run = ("dev", "bf16") if row.run == "free" else ("forced", "bf16_forced")
        out = {"row": row.row, "name": row.name, "d_dev": None, "e_ref": None, "bound": None, "chance": None,
               "device_value": None, "bf16_value": None, "note": None, "boxes": None, "box_error": None}
        missing = [r for r in (dev_run, "fp32", bf16_run) if sides[r] is None]
        ref_bad = sorted(set(row.taps) & set(bad["fp32"] + bad[bf16_run]))
        if bad[dev_run]:
            out.update(verdict="FAIL", note=f"non-finite on the device: {sorted(set(bad[dev_run]))}")
        elif missing:
            out.update(verdict="NOT-MEASURED", note=f"no file of: {missing}")
        elif ref_bad:
            out.update(verdict="INCONCLUSIVE", note=f"non-finite in a reference: {ref_bad}")
        else:
            try:
                values = [metric(row.name, sides[r], sides["fp32"], valid, text_len) for r in (dev_run, bf16_run)]
                chance = chance_distance(row, sides["fp32"], text_len) if row.row in CHANCE_ROWS else None
                v, d_dev, e_ref, bound = verdict(row.kind, *values, chance)
                out.update(verdict=v, d_dev=d_dev, e_ref=e_ref, bound=bound, chance=chance,
                           device_value=values[0], bf16_value=values[1])
                if v == "INCONCLUSIVE":
                    out["note"] = no_value_cause(row, bf16_run) if values[1] is None else \
                        "the yardstick or chance distance is not a finite number"
            except Exception as error:  # a metric that throws stops the verdict, not the other rows
                out.update(verdict="NOT-MEASURED", note=repr(error))
        if row.name in ("box_match", "matched_iou", "score_diff"):
            try:
                out["boxes"] = {"device": box_report(sides[dev_run], sides["fp32"]),
                                "yardstick": box_report(sides[bf16_run], sides["fp32"])}
            except Exception as error:
                out["box_error"] = repr(error)
        yield out


def overall(verdicts, pictures, complete):
    if not complete or "NOT-MEASURED" in verdicts:
        return "STOPPED, INCOMPLETE"
    not_scored = sum(v not in ("PASS", "FAIL") for v in verdicts)
    bad = any(v in ("FAIL", "INCONCLUSIVE") for v in verdicts)
    ok = len(verdicts) == pictures * len(ROWS) and not bad and not_scored <= MAX_NOT_SCORED
    return "PASS" if ok else "FAIL"
