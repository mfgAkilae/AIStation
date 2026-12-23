"""Test stand-in for Basalt's tools/ggufq.py: Q4_0 only, enough to take the converter's fallback dequantizer."""

from __future__ import annotations

from enum import IntEnum

import numpy as np


class GGMLQuantizationType(IntEnum):
    Q4_0 = 2


def dequantize(data, qtype: GGMLQuantizationType):
    blocks = data.reshape(-1, 18)
    scale = blocks[:, :2].copy().view("<f2").astype(np.float32)
    nibbles = np.concatenate([blocks[:, 2:] & 15, blocks[:, 2:] >> 4], axis=1)
    return (nibbles.astype(np.float32) - 8) * scale
