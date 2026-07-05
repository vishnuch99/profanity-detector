"""Download and unify the three CC0/open training datasets.

No login, API key, or Kaggle account required anywhere in this pipeline —
that was a deliberate choice (see the plan discussion) to keep the training
step reproducible for anyone who clones the repo.

Sources:
- Wikipedia Talk Labels: Toxicity (figshare, CC0) - ~100k Wikipedia talk-page
  comments, multiple crowd-worker toxicity judgements per comment.
- google/civil_comments (Hugging Face, CC0) - news-site comments, toxicity
  fraction per comment. We use one train shard (~900k rows) for scale.
- t-davidson/hate-speech-and-offensive-language (GitHub CSV) - ~24.8k tweets
  labeled hate speech / offensive / neither, closer in style to short-form
  chat text than the other two.

Output: training/data/combined.csv with columns [text, label] (label: 1 =
flag as profane/toxic/offensive, 0 = clean), ready for train.py.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).parent / "data"
FIGSHARE_ARTICLE_ID = 4563973  # Wikipedia Talk Labels: Toxicity
CIVIL_COMMENTS_PARQUET_API = (
    "https://huggingface.co/api/datasets/google/civil_comments/parquet/default/train/0.parquet"
)
DAVIDSON_CSV_URL = (
    "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/"
    "master/data/labeled_data.csv"
)


def _download(url: str, dest: Path) -> Path:
    if dest.exists():
        print(f"  already have {dest.name}, skipping download")
        return dest
    print(f"  downloading {url}")
    resp = requests.get(url, timeout=120, allow_redirects=True)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def fetch_wikipedia_talk_toxicity() -> pd.DataFrame:
    print("Fetching Wikipedia Talk Labels: Toxicity (figshare)...")
    api_resp = requests.get(f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}", timeout=30)
    api_resp.raise_for_status()
    files = {f["name"]: f["download_url"] for f in api_resp.json()["files"]}

    comments_path = _download(files["toxicity_annotated_comments.tsv"], DATA_DIR / "toxicity_annotated_comments.tsv")
    annotations_path = _download(files["toxicity_annotations.tsv"], DATA_DIR / "toxicity_annotations.tsv")

    comments = pd.read_csv(comments_path, sep="\t")
    annotations = pd.read_csv(annotations_path, sep="\t")

    # Each worker gives a binary toxicity judgement per comment; average across
    # workers per rev_id and threshold at 0.5 for the final label (standard
    # aggregation convention for this dataset).
    avg_toxicity = annotations.groupby("rev_id")["toxicity"].mean()
    comments = comments.merge(avg_toxicity.rename("avg_toxicity"), on="rev_id", how="inner")

    comments["comment"] = (
        comments["comment"]
        .str.replace("NEWLINE_TOKEN", " ", regex=False)
        .str.replace("TAB_TOKEN", " ", regex=False)
    )
    label = (comments["avg_toxicity"] >= 0.5).astype(int)
    return pd.DataFrame({"text": comments["comment"], "label": label})


def fetch_civil_comments() -> pd.DataFrame:
    print("Fetching google/civil_comments (Hugging Face, one train shard)...")
    path = _download(CIVIL_COMMENTS_PARQUET_API, DATA_DIR / "civil_comments_train_0.parquet")
    df = pd.read_parquet(path, columns=["text", "toxicity"])
    label = (df["toxicity"] >= 0.5).astype(int)
    return pd.DataFrame({"text": df["text"], "label": label})


def fetch_davidson() -> pd.DataFrame:
    print("Fetching t-davidson/hate-speech-and-offensive-language (GitHub CSV)...")
    path = _download(DAVIDSON_CSV_URL, DATA_DIR / "davidson_labeled_data.csv")
    df = pd.read_csv(path)
    # class: 0 = hate speech, 1 = offensive language, 2 = neither
    label = (df["class"].isin([0, 1])).astype(int)
    return pd.DataFrame({"text": df["tweet"], "label": label})


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    frames = [
        fetch_wikipedia_talk_toxicity(),
        fetch_civil_comments(),
        fetch_davidson(),
    ]
    for name, frame in zip(["wikipedia_talk", "civil_comments", "davidson"], frames):
        print(f"  {name}: {len(frame)} rows, {frame['label'].mean():.1%} positive")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["text"])
    combined = combined[combined["text"].str.strip().str.len() > 0]
    combined = combined.drop_duplicates(subset=["text"])

    out_path = DATA_DIR / "combined.csv"
    combined.to_csv(out_path, index=False)
    print(f"\nWrote {len(combined)} rows to {out_path} ({combined['label'].mean():.1%} positive)")


if __name__ == "__main__":
    sys.exit(main())
