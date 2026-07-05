# Training pipeline

Offline, one-time steps to (re)produce `profanitydetector/src/main/res/raw/profanity_weights.bin`.
Not part of the Android build — plain Python, run manually.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python3 fetch_data.py           # downloads the 3 datasets into data/ (gitignored)
python3 train.py                # vectorizes + fits the linear model, prints metrics
python3 export_model.py         # packs weights into the Android raw resource
python3 generate_golden_tests.py  # (re)generates the Kotlin parity test fixture
```

`hashing.py` is the canonical spec for normalization, char-n-gram
extraction, hashing, and score combination — it must stay in sync with
`TextNormalizer.kt` / `HashedNGramScorer.kt` in the library module. See
`MODEL_FORMAT.md` for the binary weight file layout.
