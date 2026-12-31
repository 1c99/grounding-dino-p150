"""The gate rows on tiny hand-made values."""

import math
from unittest.mock import ANY

import pytest
import torch

from tt_gdino import gate

NAN, INF = float("nan"), float("inf")


def det(boxes, scores, labels):
    return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "scores": torch.tensor(scores),
            "labels": labels}


def test_match_pairs_by_iou_and_phrase():
    a = det([[0, 0, 10, 10], [20, 20, 30, 30]], [0.9, 0.8], ["a cat", "a sofa"])
    b = det([[0, 0, 10, 11], [20, 20, 30, 30]], [0.85, 0.8], ["a cat", "a cat"])
    got = gate.match(a, b)
    assert [(i, j) for i, j, _ in got["pairs"]] == [(0, 0)]
    assert got["n_side"] == 2 and got["n_ref"] == 2


def test_a_near_threshold_box_takes_its_partner_out():
    a = det([[0, 0, 10, 10]], [0.2501], ["a cat"])
    b = det([[0, 0, 10, 10]], [0.9], ["a cat"])
    got = gate.match(a, b)
    assert got["pairs"] == [] and got["n_side"] == 0 and got["n_ref"] == 0 and got["left_out"] == (1, 1)


def test_shared_rows_align_by_proposal_index():
    assert gate.shared_rows([5, 7, 9], [9, 5, 1]) == ([2, 0], [0, 1])


def test_verdict_rule():
    assert gate.verdict("similarity", 0.999, 0.999)[0] == "PASS"
    assert gate.verdict("similarity", 0.99, 0.999)[0] == "FAIL"
    assert gate.verdict("similarity", None, 0.999)[0] == "FAIL"
    assert gate.verdict("similarity", 0.999, None)[0] == "INCONCLUSIVE"
    assert gate.verdict("agreement", None, None)[0] == "INCONCLUSIVE"
    assert gate.verdict("abs_unitless", 0.001, 0.0) == ("PASS", 0.001, 0.0, 0.002)


def test_no_metric_turns_nan_into_a_number():
    for kind in gate.FLOORS:
        for value in (NAN, INF, -INF, None):
            assert math.isnan(gate.distance(kind, value))
    assert gate.verdict("similarity", NAN, 0.999)[0] == "FAIL"
    assert gate.verdict("similarity", 0.999, NAN)[0] == "INCONCLUSIVE"
    nan_box = det([[0, 0, 10, NAN]], [0.9], ["a cat"])
    good = det([[0, 0, 10, 10]], [0.9], ["a cat"])
    sides = {"detections": nan_box}, {"detections": good}
    for name in ("box_match", "matched_iou", "score_diff"):
        assert math.isnan(gate.metric(name, *sides, None, 3))


def test_chance_rule():
    assert gate.verdict("abs_unitless", 0.2, 0.3, chance=0.3)[0] == "cannot fail"
    assert gate.verdict("abs_unitless", 0.001, 0.01, chance=0.3)[0] == "PASS"
    assert gate.verdict("abs_unitless", 0.9, 0.3, chance=0.3)[0] == "FAIL"
    assert gate.verdict("abs_unitless", 0.001, 0.01, chance=NAN)[0] == "INCONCLUSIVE"
    assert gate.CHANCE_ROWS == ("S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S7.6", "S8")


def test_rows():
    assert len(gate.ROWS) == 26
    assert [r.row for r in gate.ROWS if r.run == "forced"] == [
        "F7.1", "F7.2", "F7.3", "F7.4", "F7.5", "F7.6", "F8", "FD1", "FD2", "FD3"]


def test_bad_taps_allows_only_the_pad_columns():
    logits = torch.zeros(1, 4, 6)
    logits[..., 3:] = -INF
    assert gate.bad_taps({"logits": logits, "dec_logits_2": logits, "topk": torch.arange(4)}, 3) == []
    for change in ((0, 0, 1, -INF), (0, 0, 1, NAN), (0, 0, 4, 0.0), (0, 0, 4, INF), (0, 0, 4, NAN)):
        wrong = logits.clone()
        wrong[change[0], change[1], change[2]] = change[3]
        assert gate.bad_taps({"logits": wrong}, 3) == ["logits"], change
    assert gate.bad_taps({"enc_vision": torch.tensor([1.0, -INF])}, 3) == ["enc_vision"]


TEXT, QUERIES, PROPOSALS = 3, 8, 12


def side():
    g = torch.Generator().manual_seed(0)
    taps = {name: torch.randn(1, 6, 4, generator=g) for name in gate.PCC_TAPS}
    taps["enc_score"] = torch.randn(1, PROPOSALS, generator=g)
    taps["topk"] = torch.arange(QUERIES)[None]
    for name in (*(f"dec_logits_{i}" for i in range(1, 7)), "logits"):
        taps[name] = torch.full((1, QUERIES, 5), -INF)
        taps[name][..., :TEXT] = torch.randn(1, QUERIES, TEXT, generator=g)
    taps["pred_boxes"] = torch.rand(1, QUERIES, 4, generator=g)
    taps["detections"] = det([[0, 0, 10, 10]], [0.9], ["a cat"])
    return taps


def score(edit=None, recorded=None):
    """Rows of one picture whose five sides are equal, after edit(sides)."""
    sides = {role: side() for role in ("fp32", "bf16", "bf16_forced", "dev", "forced")}
    if edit:
        edit(sides)
    rows = gate.score_picture(sides, recorded or {}, torch.ones(PROPOSALS, dtype=torch.bool), TEXT)
    return {r["row"]: r for r in rows}


def verdicts(rows, wanted):
    return {name for name, r in rows.items() if r["verdict"] == wanted}


ALL = {r.row for r in gate.ROWS}
FREE = {r.row for r in gate.ROWS if r.run == "free"}
FORCED = ALL - FREE


def reading(tap, run):
    return {r.row for r in gate.ROWS if r.run == run and tap in r.taps}


def test_equal_sides_pass_every_row():
    assert verdicts(score(), "PASS") == ALL


def test_nan_on_the_device_fails_every_row_of_that_run():
    def edit(sides):
        sides["dev"]["vision_in"][0, 0, 0] = NAN

    rows = score(edit)
    assert verdicts(rows, "FAIL") == FREE and verdicts(rows, "PASS") == FORCED


def test_a_tap_the_device_step_saw_bad_fails_the_run():
    rows = score(recorded={"forced": ["box_delta"]})
    assert verdicts(rows, "FAIL") == FORCED


def test_nan_in_bf16_or_fp32_is_inconclusive_for_the_rows_that_read_it():
    for role, run in (("bf16", "free"), ("bf16_forced", "forced")):
        def edit(sides, role=role):
            sides[role]["pred_boxes"][0, 0, 0] = NAN

        assert verdicts(score(edit), "INCONCLUSIVE") == reading("pred_boxes", run)

    def edit_fp32(sides):
        sides["fp32"]["enc_text"][0, 0, 0] = NAN

    rows = score(edit_fp32)
    assert verdicts(rows, "INCONCLUSIVE") == {"S4"} and rows["S4"]["d_dev"] is None


def test_inf_outside_the_pad_columns():
    def edit(sides):
        sides["forced"]["dec_logits_3"][0, 0, 0] = -INF

    assert verdicts(score(edit), "FAIL") == FORCED

    def edit_ref(sides):
        sides["fp32"]["dec_logits_3"][0, 0, 4] = INF

    assert verdicts(score(edit_ref), "INCONCLUSIVE") == {"S7.3", "F7.3"}


def test_constant_bf16_tap_gives_nan_pcc_and_is_inconclusive():
    def edit(sides):
        sides["bf16"]["text_in"] = torch.ones(1, 6, 4)

    assert verdicts(score(edit), "INCONCLUSIVE") == {"S2"}


def test_missing_file_and_throwing_metric_are_not_measured():
    def gone(sides):
        sides["bf16_forced"] = None

    assert verdicts(score(gone), "NOT-MEASURED") == FORCED

    def no_detections(sides):
        del sides["dev"]["detections"]

    assert verdicts(score(no_detections), "NOT-MEASURED") == {"D1", "D2", "D3"}


def test_overall():
    n = len(gate.ROWS)
    assert gate.overall(["PASS"] * 3 * n, 3, True) == "PASS"
    assert gate.overall(["PASS"] * (3 * n - 8) + ["cannot fail"] * 8, 3, True) == "PASS"
    assert gate.overall(["PASS"] * (3 * n - 9) + ["cannot fail"] * 9, 3, True) == "FAIL"
    for wrong in ("FAIL", "INCONCLUSIVE"):
        assert gate.overall(["PASS"] * (3 * n - 1) + [wrong], 3, True) == "FAIL"
    assert gate.overall(["PASS"] * (3 * n - 1), 3, True) == "FAIL"  # a row dropped
    assert gate.overall(["PASS"] * 3 * n, 3, False) == "STOPPED, INCOMPLETE"
    assert gate.overall(["PASS"] * (3 * n - 1) + ["NOT-MEASURED"], 3, True) == "STOPPED, INCOMPLETE"


def test_d_rows_report_boxes_and_name_a_yardstick_without_a_pair():
    def edit(sides):
        sides["bf16"]["detections"] = det([[50, 50, 60, 60]], [0.7], ["a cat"])

    rows = score(edit)
    for name in ("D2", "D3"):
        assert rows[name]["verdict"] == "INCONCLUSIVE"
        assert rows[name]["note"] == "ref_bf16 and ref_fp32 keep no box pair on this picture"
    for name in ("D1", "D2", "D3", "FD1", "FD2", "FD3"):
        assert set(rows[name]["boxes"]) == {"device", "yardstick"}
    assert rows["D2"]["boxes"]["yardstick"]["unmatched_side"] == [(0, pytest.approx(0.7), ANY)]
    assert rows["D2"]["boxes"]["yardstick"]["unmatched_ref"] == [(0, pytest.approx(0.9), ANY)]
    assert rows["D2"]["boxes"]["device"]["left_out"] == (0, 0) and rows["S1"]["boxes"] is None
