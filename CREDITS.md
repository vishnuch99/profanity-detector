# Credits

## Training data

The bundled model is trained on three publicly available, CC0-licensed
datasets — no Kaggle account or API key required to reproduce the training
run (`training/fetch_data.py`):

- **Wikipedia Talk Labels: Toxicity** — Wulczyn, Thain, Dixon, *"Ex Machina:
  Personal Attacks Seen at Scale"* (2017), released under CC0 via
  [figshare](https://figshare.com/articles/dataset/Wikipedia_Talk_Labels_Toxicity/4563973).
- **`google/civil_comments`** — the Civil Comments Platform archive, released
  under CC0, distributed via [Hugging Face](https://huggingface.co/datasets/google/civil_comments).
- **`t-davidson/hate-speech-and-offensive-language`** — Davidson, Warmsley,
  Macy, Weber, *"Automated Hate Speech Detection and the Problem of Offensive
  Language"* (ICWSM 2017), [GitHub](https://github.com/t-davidson/hate-speech-and-offensive-language).

Only the *derived model weights* (a fixed-size array of numbers) are
distributed in this repo — none of the original dataset text is redistributed.

## Prior art

The general approach — a linear classifier over hashed/counted text
features, favoring simplicity and size over deep learning — is directly
inspired by [`alt-profanity-check`](https://github.com/dimitrismistriotis/alt-profanity-check)
(MIT), a Python library using `CountVectorizer` + `LinearSVC`. No code from
that project is used here; this library independently implements a
char-n-gram hashing variant of the same idea in pure Kotlin for Android,
with no native/Python runtime dependency.
