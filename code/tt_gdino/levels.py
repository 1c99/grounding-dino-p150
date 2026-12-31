# ----- begin licence header (added in the public copy) -----
# Derived from Hugging Face transformers v5.12.1,
#   src/transformers/models/grounding_dino/modeling_grounding_dino.py
# Copyright 2024 IDEA Research and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE). This file was changed.
# ----- end licence header -----
"""Feature-pyramid sizes for one input size (strides 8, 16, 32, 64)."""

from __future__ import annotations

from math import ceil


def spatial_shapes(height: int, width: int) -> list[tuple[int, int]]:
    # levels 1-3 are Swin stages 2-4 (patch 4, then three halvings that round up); level 4 is a 3x3 stride-2 conv
    stage = [(ceil(height / 4), ceil(width / 4))]
    for _ in range(3):
        h, w = stage[-1]
        stage.append((ceil(h / 2), ceil(w / 2)))
    h, w = stage[-1]
    return stage[1:] + [(ceil(h / 2), ceil(w / 2))]
