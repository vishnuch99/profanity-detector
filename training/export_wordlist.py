"""Copy always_flag_words.txt into the Android module as a raw resource.

Shipped as-is (not pre-normalized) — both the Python and Kotlin loaders
normalize each line themselves, so the on-disk file stays human-editable.
"""

from __future__ import annotations

import sys
from pathlib import Path

SOURCE_PATH = Path(__file__).parent / "always_flag_words.txt"
OUTPUT_PATH = (
    Path(__file__).parent.parent
    / "profanitydetector"
    / "src"
    / "main"
    / "res"
    / "raw"
    / "always_flag_words.txt"
)


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(SOURCE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Copied {SOURCE_PATH} -> {OUTPUT_PATH}")


if __name__ == "__main__":
    sys.exit(main())
