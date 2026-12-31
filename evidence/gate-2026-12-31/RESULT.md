# Frozen gate result, 2026-12-31: FAIL, 77 of 78 rows pass

The first result on record. Gate `docs/GATES.md` sha256 `1f788a8b…` (freeze commit `12ed480e`); reference, device and score steps
each ran once, at commit `3e291f3`, on the test PC's p150a, all complete on attempt 1 (`ledger.json`): references 17:13:43-17:14:17,
device 17:14:24-17:15:38, score 17:15:45-17:15:49 KST. No row is "not scored"; no row is INCONCLUSIVE.

**The one failing row:** P1, D3 `score_diff` (the confidence difference of the matched boxes on the sheep picture):
`d_dev` 0.00740, `e_ref` 0.00284 (bfloat16 on the CPU), bound 0.00626 (1.5 x `e_ref` + the floor), so `d_dev / bound` = 1.18.
Every other row of the 78 passes. No device tensor read back held a non-finite value; the repeated forward gave equal bytes on all
three pictures.

By the gate's rule a FAIL stays a FAIL: no precision setting, threshold or block placement changes now to turn it into a PASS, and a
later fix needs fresh pictures (section 5, step 4).

Files: `report.json` (every row with its values), `rows.jsonl` (the rows as printed), `ledger.json`, and the reference and score logs.
The device log stays on the test PC outside the repo because it names a folder of that PC (sha256
`c11b602a169ecb8f09c62e630f1612dbfb54040a391a3f2fefe130ebd01deaa6`). Picture P2's boxes appear here only as coordinates and scores;
the picture and its tensors are not in the repo.
