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
python3 export_wordlist.py      # copies always_flag_words.txt into the Android raw resource
python3 generate_golden_tests.py  # (re)generates the Kotlin parity test fixture
```

`hashing.py` is the canonical spec for normalization, char-n-gram
extraction, hashing, and score combination — it must stay in sync with
`TextNormalizer.kt` / `HashedNGramScorer.kt` in the library module. See
`MODEL_FORMAT.md` for the binary weight file layout.

`always_flag_words.txt` is a separate, independent hard-override layer (not
part of the trained model) — see its header comment for scope/rationale.
Editing it doesn't require retraining, just re-running `export_wordlist.py`.

If you change `hashing.py` (normalization, n-gram extraction, etc.),
`train.py` automatically detects that and re-vectorizes from scratch rather
than reusing its feature cache — see `load_or_vectorize`'s mtime check.
