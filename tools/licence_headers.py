"""The licence header blocks of the ten files derived from transformers.

The public copy carries one block at the very top of each of them; the development files, which the frozen gate pins by
sha256, carry none. `python tools/licence_headers.py <tree>` adds the blocks to an export of this repository;
tools/judged_copy.py removes exactly these blocks again."""

from __future__ import annotations

import os
import sys

BEGIN = "# ----- begin licence header (added in the public copy) -----"
END = "# ----- end licence header -----"
IDEA = ("Copyright 2024 IDEA Research and The HuggingFace Inc. team. All rights reserved.",)
GROUNDING_DINO = ("grounding_dino/modeling_grounding_dino.py", IDEA)
SOURCES = {
    # file under code/tt_gdino: (file under transformers' src/transformers/models, its copyright lines)
    **{name: GROUNDING_DINO for name in ("model.py", "encoder.py", "decoder.py", "heads.py", "neck.py", "levels.py",
                                         "reference.py")},
    "msda.py": ("deformable_detr/modeling_deformable_detr.py",
                ("Copyright 2022 SenseTime and The HuggingFace Inc. team. All rights reserved.",)),
    "swin.py": ("swin/modeling_swin.py",
                ("Copyright 2022 Microsoft Research and The HuggingFace Inc. team. All rights reserved.",)),
    "bert.py": ("bert/modeling_bert.py",
                ("Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.",
                 "Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.")),
}
DERIVED = {f"code/tt_gdino/{name}": source for name, source in SOURCES.items()}


def block(path):
    """The bytes the public copy puts before the file at `path` (relative to the repository)."""
    source, copyrights = DERIVED[path]
    lines = [BEGIN, "# Derived from Hugging Face transformers v5.12.1,", f"#   src/transformers/models/{source}",
             *(f"# {line}" for line in copyrights),
             "# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.", END]
    return ("\n".join(lines) + "\n").encode()


def add(root):
    """Puts each block at the top of its file. Refuses a file that already has one."""
    for path in DERIVED:
        full = os.path.join(root, path)
        with open(full, "rb") as fh:
            data = fh.read()
        if data.startswith(BEGIN.encode()):
            raise SystemExit(f"refused: {path} already has a header")
        with open(full, "wb") as fh:
            fh.write(block(path) + data)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: licence_headers.py <exported tree>")
    add(sys.argv[1])
