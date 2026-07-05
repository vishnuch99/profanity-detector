"""Score a fixed set of test strings with the trained Python model and dump
expected outputs as a JSON fixture. The Kotlin test
(profanitydetector/src/test/kotlin/.../GoldenFileTest.kt) reads the same
fixture and asserts its from-scratch Kotlin port produces matching scores.
This is the safety net against training/inference drift between the two
independent implementations of hashing.py's logic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from hashing import score

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_NPZ = ARTIFACTS_DIR / "model.npz"
OUTPUT_PATH = (
    Path(__file__).parent.parent
    / "profanitydetector"
    / "src"
    / "test"
    / "resources"
    / "golden_tests.json"
)

TEST_CASES: list[dict] = [
    {"text": "Have a wonderful day!", "context": []},
    {"text": "Let's grab coffee tomorrow morning.", "context": []},
    {"text": "You are a fucking idiot", "context": []},
    {"text": "shut the hell up you piece of shit", "context": []},
    {"text": "sh1t you're such an a$$hole", "context": []},
    {"text": "f u c k you", "context": []},
    {"text": "soooooo dumbbbbb, what an idiotttt", "context": []},
    {"text": "", "context": []},
    {"text": "😀😀😀", "context": []},
    {"text": "...", "context": []},
    {"text": "ok", "context": ["you're a fucking moron", "shut up idiot"]},
    {"text": "ok", "context": ["have a great day", "see you soon"]},
    {"text": "Café résumé naïve", "context": []},
    {"text": "This movie was a total bomb, absolutely terrible plot.", "context": []},
]


def main() -> None:
    data = np.load(MODEL_NPZ)
    coef = data["coef"]
    intercept = float(data["intercept"])

    results = []
    for case in TEST_CASES:
        confidence = score(case["text"], case["context"], coef, intercept)
        results.append(
            {
                "text": case["text"],
                "context": case["context"],
                "expectedConfidence": confidence,
                "expectedFlagged": confidence >= 0.5,
            }
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"Wrote {len(results)} golden cases to {OUTPUT_PATH}")
    for r in results:
        print(f"  {r['expectedConfidence']:.3f} ({'FLAG' if r['expectedFlagged'] else 'ok'}) - {r['text']!r} ctx={r['context']}")


if __name__ == "__main__":
    sys.exit(main())
