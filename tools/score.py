"""Score the rows of docs/GATES.md once, from the files of the run root whose sha256 the manifest and the device record
hold. Prints each row as it is scored and appends it to <run root>/rows.jsonl; writes <run root>/report.json. Every end
without a verdict (a failed import or argument, a step that did not run, a refused module, pin, commit, private-data or
environment rule, an exception, a missing file, a throwing metric or box report) prints "stopped, incomplete" with the
reason and the rows measured so far, and exits non-zero."""

from __future__ import annotations

import sys
import traceback

try:
    import argparse
    import json
    import os
    from types import SimpleNamespace

    from safetensors.torch import load_file

    import common
    import rules
    from tt_gdino import gate
    from tt_gdino.heads import proposals
    from tt_gdino.levels import spatial_shapes
except BaseException as error:  # a failed import ends like every other end without a verdict
    if __name__ != "__main__":
        raise
    traceback.print_exc()
    print(f"STOPPED, INCOMPLETE: {error!r}\n0 rows measured")
    sys.exit(1)

SIDES = {"fp32": "refs", "bf16": "refs", "bf16_forced": "refs", "dev": "device", "forced": "device"}


def record_of(folder, name):
    path = os.path.join(folder, name)
    return json.load(open(path)) if os.path.exists(path) else None


def listed_files(folder, record):
    """The listed files that exist. A listed file with another sha256 is refused."""
    found = set()
    for name, entry in (record or {}).get("files", {}).items():
        path = os.path.join(folder, name)
        if os.path.exists(path):
            rules.require(common.sha256(path) == entry["sha256"], f"{name} is not the listed file")
            found.add(path)
    return found


def side_of(proc, path, input_ids):
    taps = load_file(path)
    try:
        out = SimpleNamespace(logits=taps["logits"], pred_boxes=taps["pred_boxes"])
        found = proc.post_process_grounded_object_detection(
            out, input_ids, threshold=0.25, text_threshold=0.25, target_sizes=[(480, 640)])[0]
        taps["detections"] = {"boxes": found["boxes"], "scores": found["scores"], "labels": found["text_labels"]}
    except Exception as error:  # the D rows of this side then read "not measured"
        print(f"post-processing failed for {os.path.basename(path)}: {error!r}")
    return taps


def line(row):
    text = " ".join(str(row[k]) for k in ("picture", "row", "name", "verdict", "d_dev", "e_ref", "bound"))
    return text + (f"  [{row['note']}]" if row["note"] else "")


def box_lines(row):
    """The D rows' left-out counts and unmatched boxes (index, score, xyxy pixels), device and yardstick against
    fp32."""
    if row.get("box_error"):
        yield f"  {row['picture']} {row['row']} box report failed: {row['box_error']}"
    for side, found in (row["boxes"] or {}).items():
        head = f"  {row['picture']} {row['row']} {side}:"
        if found is None:
            yield f"{head} no finite detections to compare"
        else:
            yield (f"{head} left out {found['left_out'][0]} of its own, {found['left_out'][1]} of fp32; unmatched "
                   f"{found['unmatched_side']}, unmatched fp32 {found['unmatched_ref']}")


def stopped(reason, rows):
    print(f"STOPPED, INCOMPLETE: {reason}")
    print(f"{len(rows)} rows measured")
    for row in rows:
        print(line(row), *box_lines(row), sep="\n")


def main():
    rows, claimed = [], []
    try:
        ap = argparse.ArgumentParser()
        ap.add_argument("--weights", required=True)
        ap.add_argument("--inputs", required=True)
        ap.add_argument("--dry-run", metavar="RUN_ROOT", help="random weights, its own run root")
        report = score(ap.parse_args(), rows, claimed)
    except BaseException as error:  # whatever stops the scorer, it says so and never passes
        if isinstance(error, SystemExit) and error.code == 0:  # --help
            raise
        traceback.print_exc()
        stopped(repr(error), rows)
        if claimed:
            unfinished(*claimed, repr(error))
        raise SystemExit(1) from error
    if report["verdict"] == "STOPPED, INCOMPLETE":
        stopped("a step, a file, a metric or a box report is missing", rows)
    print(report["verdict"], f"{report['passed']} of {len(rows)} rows pass, {report['not_scored']} not scored")
    print("freeze commit", report["freeze_commit"])
    if report["verdict"] == "STOPPED, INCOMPLETE":
        raise SystemExit(1)


def unfinished(root, step, attempt, detail):
    """After a failure past the claim. A report that is in place was written after its ledger entry was finished,
    which then stands; otherwise the entry says incomplete and no partial report is left."""
    report = os.path.join(root, "report.json")
    if os.path.exists(report):
        return
    if os.path.exists(report + ".partial"):
        os.remove(report + ".partial")
    rules.finish(root, step, attempt, "incomplete", detail)


def score(args, rows, claimed):
    """Appends to rows as they are measured; claimed gets the ledger entry once the one score run is taken."""
    rules.check_modules()
    code, pinned = rules.commit(), rules.pins()
    rules.check_code(pinned)
    rules.check_private()
    present = rules.check_inputs(args.inputs, pinned, must_exist=False)
    weights = rules.check_weights(args.weights, pinned, args.dry_run)
    root = rules.run_root(args.dry_run)
    if args.dry_run:
        rules.check_dry_weights(root, weights)
    report_path = os.path.join(root, "report.json")
    rules.require(not os.path.exists(report_path), "a report is already in the run root")
    entries = rules.ledger(root)
    steps = {e["step"]: e for e in entries}  # the last attempt of each step
    rules.require("refs" in steps and "device" in steps, "the reference and device steps have not both run")
    folders = {"refs": os.path.join(root, "refs"),
               "device": os.path.join(root, f"device-{steps['device']['attempt']}")}
    records = {"refs": record_of(folders["refs"], "manifest.json"),
               "device": record_of(folders["device"], "device.json")}
    for record in records.values():
        if record is not None:
            rules.require(record["dry_run"] == bool(args.dry_run), "a dry-run record and a real run do not mix")
            rules.require(record["weights_sha256"] == weights, "a record of other weights")
            rules.check_commits(record["commit"], code)
    environment = common.environment()
    if records["refs"] is not None:
        rules.require(records["refs"]["environment"] == environment,
                      "this environment is not the one the reference step recorded")
    if records["device"] is not None:
        rules.require(records["device"].get("environment") == common.device_environment(),
                      "this ttnn and tt-metal are not the ones the device step recorded")
    if all(records.values()):
        rules.check_commits(records["refs"]["commit"], records["device"]["commit"])
    have = listed_files(folders["refs"], records["refs"]) | listed_files(folders["device"], records["device"])
    complete = all(steps[s]["status"] == "complete" for s in ("refs", "device")) and all(
        r is not None and r["complete"] for r in records.values())
    attempt = rules.claim(root, "score")
    claimed.extend((root, "score", attempt))
    proc = common.processor(args.weights)
    valid = proposals(spatial_shapes(480, 640))[1][0, :, 0]
    with open(os.path.join(root, "rows.jsonl"), "x") as log:
        for pic in common.PICTURES:
            sides, text_len = dict.fromkeys(SIDES), 0
            if pic in present:
                ids = load_file(os.path.join(args.inputs, f"{pic}.safetensors"))["input_ids"]
                text_len = ids.shape[1]
                for role, step in SIDES.items():
                    path = os.path.join(folders[step], f"{pic}_{role}.safetensors")
                    if path in have:
                        sides[role] = side_of(proc, path, ids)
            seen = ((records["device"] or {}).get("pictures", {}).get(pic, {})).get("nonfinite", {})
            for row in gate.score_picture(sides, seen, valid, text_len):
                rows.append({"picture": pic, **row})
                log.write(json.dumps(rows[-1]) + "\n")
                log.flush()
                print(line(rows[-1]), *box_lines(rows[-1]), sep="\n", flush=True)
    verdicts = [r["verdict"] for r in rows]
    complete = complete and not any(r["box_error"] for r in rows)
    report = {
        "verdict": gate.overall(verdicts, len(common.PICTURES), complete),
        "passed": verdicts.count("PASS"), "rows_total": len(rows),
        "not_scored": sum(v not in ("PASS", "FAIL") for v in verdicts),
        "dry_run": bool(args.dry_run), "freeze_commit": rules.freeze_commit(), "environment": environment,
        "score_commit": code, "gates_sha256": common.sha256(rules.GATES),
        "reference_commit": (records["refs"] or {}).get("commit"),
        "device_commit": (records["device"] or {}).get("commit"),
        "device_environment": (records["device"] or {}).get("environment"),
        "device": (records["device"] or {}).get("pictures"), "rows": rows,
    }
    rules.finish(root, "score", attempt, "complete" if report["verdict"] in ("PASS", "FAIL") else "incomplete")
    report["ledger"] = rules.ledger(root)
    rules.write_json(report_path, report)  # last, and atomic: no report exists before its ledger entry is finished
    return report


if __name__ == "__main__":
    main()
