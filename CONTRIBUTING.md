# Contributing to grounding-dino-p150

Issues and pull requests are welcome.

## Before you start

- **Research use only.**
- **No private pictures.** Never attach a picture that shows a person, a number plate or anything else private.
- **No weights, pictures or tensors in the repository.** The weights are downloaded from IDEA-Research's repository.

## Check your change

```bash
pip install -e ".[test]" ruff==0.17.7
ruff check .
python -m pytest -q -m "not device"   # host tests: no Tenstorrent card needed
```

CI runs the same two checks. The tests marked `device` need a card; say in the pull request if you ran them.

## Rules for accuracy and speed

- **Never loosen the frozen gate or edit its file** (`docs/GATES.md`). A gate that fails on your change is a result to
  report, not a bound to move.
- A change to a pinned file means the released code is no longer the judged code; say so in the pull request.
- **Every number needs its record**, with the machine and date it was measured on.

## Pull requests

- One change per pull request, with a short description of what changes for a user.
- Add a line under `## [Unreleased]` in `CHANGELOG.md`.
