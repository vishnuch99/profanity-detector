"""Pack the trained coef_/intercept_ into the binary format ModelAsset.kt
reads. See MODEL_FORMAT.md for the exact byte layout."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

from hashing import N_FEATURES

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_NPZ = ARTIFACTS_DIR / "model.npz"
OUTPUT_PATH = (
    Path(__file__).parent.parent
    / "profanitydetector"
    / "src"
    / "main"
    / "res"
    / "raw"
    / "profanity_weights.bin"
)

MAGIC = b"PDW1"
VERSION = 1
QUANTIZATION_FLOAT32 = 0


def main() -> None:
    data = np.load(MODEL_NPZ)
    coef = data["coef"].astype("<f4")
    intercept = float(data["intercept"])

    if coef.shape[0] != N_FEATURES:
        raise ValueError(f"expected {N_FEATURES} weights, got {coef.shape[0]}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<i", VERSION))
        f.write(struct.pack("<i", N_FEATURES))
        f.write(struct.pack("<i", QUANTIZATION_FLOAT32))
        f.write(coef.tobytes())
        f.write(struct.pack("<f", intercept))

    size_kb = OUTPUT_PATH.stat().st_size / 1024
    print(f"Wrote {OUTPUT_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    sys.exit(main())
