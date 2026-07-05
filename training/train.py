"""Train the hashed char-n-gram linear profanity/toxicity classifier.

Feature extraction goes through hashing.py (not sklearn's HashingVectorizer)
specifically so that the exact same, simple, fully-specified algorithm can be
reproduced in Kotlin at inference time without needing to replicate sklearn's
internal (and version-dependent) hashing scheme.

Uses SGDClassifier rather than LogisticRegression(solver="liblinear"): on a
~1M-row x 262,144-column sparse matrix, liblinear's dual coordinate descent
took ~83 minutes and still failed to converge. SGD is the standard choice for
problems this wide and sparse — each epoch is a single linear-time pass over
the data, and it reaches a comparable (here, better) optimum in a couple of
minutes.

After fitting, the decision threshold is calibrated by sweeping thresholds
on the held-out validation split and picking the one that maximizes F1, then
folding that threshold into the exported intercept (see `calibrate_intercept`)
so that the Kotlin side can keep comparing confidence >= 0.5. This means the
exported `confidence` is a useful ranking/flagging score but is not a
rigorously calibrated probability — noted in MODEL_FORMAT.md.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from hashing import N_FEATURES, bucket_counts

DATA_PATH = Path(__file__).parent / "data" / "combined.csv"
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
CACHE_X_PATH = ARTIFACTS_DIR / "vectorized_X.npz"
CACHE_Y_PATH = ARTIFACTS_DIR / "vectorized_y.npy"


def vectorize(texts: list[str]) -> sp.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    data: list[int] = []
    for i, text in enumerate(texts):
        for bucket, count in bucket_counts(text).items():
            rows.append(i)
            cols.append(bucket)
            data.append(count)
    return sp.csr_matrix(
        (data, (rows, cols)), shape=(len(texts), N_FEATURES), dtype=np.float32
    )


HASHING_MODULE_PATH = Path(__file__).parent / "hashing.py"


def load_or_vectorize() -> tuple[sp.csr_matrix, np.ndarray]:
    if (
        CACHE_X_PATH.exists()
        and CACHE_Y_PATH.exists()
        and CACHE_X_PATH.stat().st_mtime > DATA_PATH.stat().st_mtime
        # also invalidate if the feature-extraction logic itself changed —
        # otherwise a hashing.py edit silently trains on stale features.
        and CACHE_X_PATH.stat().st_mtime > HASHING_MODULE_PATH.stat().st_mtime
    ):
        print(f"Loading cached vectorized features from {CACHE_X_PATH}...")
        return sp.load_npz(CACHE_X_PATH), np.load(CACHE_Y_PATH)

    print(f"Loading {DATA_PATH}...")
    # keep_default_na=False: raw text can legitimately contain tokens like
    # "NA"/"null" that pandas would otherwise silently turn into NaN on reload.
    df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[])
    texts = df["text"].astype(str).tolist()
    labels = df["label"].to_numpy()
    print(f"  {len(texts)} rows, {labels.mean():.1%} positive")

    print("Vectorizing (hashed char 3-5-gram counts)...")
    t0 = time.time()
    X = vectorize(texts)
    print(f"  done in {time.time() - t0:.1f}s, nnz={X.nnz:,}, shape={X.shape}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    sp.save_npz(CACHE_X_PATH, X)
    np.save(CACHE_Y_PATH, labels)
    return X, labels


def sweep_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float, float, float]:
    """Return (threshold, precision, recall, f1) maximizing F1 on (y_true, probs)."""
    best = (0.5, 0.0, 0.0, -1.0)
    for t in np.arange(0.05, 0.96, 0.01):
        preds = (probs >= t).astype(int)
        p = precision_score(y_true, preds, zero_division=0)
        r = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best[3]:
            best = (float(t), float(p), float(r), float(f1))
    return best


def calibrate_intercept(intercept: float, threshold: float) -> float:
    """Shift the intercept so that `sigmoid(z) >= threshold` becomes
    equivalent to `sigmoid(z') >= 0.5` — lets Kotlin keep a fixed 0.5 cutoff."""
    logit_threshold = math.log(threshold / (1.0 - threshold))
    return intercept - logit_threshold


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X, labels = load_or_vectorize()

    X_train, X_val, y_train, y_val = train_test_split(
        X, labels, test_size=0.1, random_state=42, stratify=labels
    )

    print("Training SGDClassifier (log_loss)...")
    t0 = time.time()
    # alpha=1e-5 chosen via a small offline sweep (1e-7..1e-5): higher alpha
    # consistently improved val ROC AUC (0.875 -> 0.912) and best-threshold F1
    # on this feature space, so this is the more-regularized end deliberately.
    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-5,
        max_iter=600,
        tol=1e-5,
        class_weight=None,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    print(f"  trained in {time.time() - t0:.1f}s, n_iter_={clf.n_iter_}")

    probs = clf.predict_proba(X_val)[:, 1]
    preds_default = (probs >= 0.5).astype(int)
    print()
    print("-- at default 0.5 threshold --")
    print(f"accuracy:          {accuracy_score(y_val, preds_default):.3f}")
    print(f"balanced accuracy: {balanced_accuracy_score(y_val, preds_default):.3f}")
    print(f"precision:         {precision_score(y_val, preds_default, zero_division=0):.3f}")
    print(f"recall:            {recall_score(y_val, preds_default, zero_division=0):.3f}")
    print(f"f1:                {f1_score(y_val, preds_default, zero_division=0):.3f}")
    print(f"roc_auc:           {roc_auc_score(y_val, probs):.3f}")

    threshold, precision, recall, f1 = sweep_best_threshold(y_val, probs)
    print()
    print(f"-- best F1 threshold: {threshold:.2f} --")
    print(f"precision: {precision:.3f}  recall: {recall:.3f}  f1: {f1:.3f}")
    preds_calibrated = (probs >= threshold).astype(int)
    print(f"balanced accuracy: {balanced_accuracy_score(y_val, preds_calibrated):.3f}")
    print("confusion matrix [[tn fp] [fn tp]]:")
    print(confusion_matrix(y_val, preds_calibrated))

    coef = clf.coef_[0].astype(np.float32)
    raw_intercept = float(clf.intercept_[0])
    calibrated_intercept = np.float32(calibrate_intercept(raw_intercept, threshold))

    np.savez(ARTIFACTS_DIR / "model.npz", coef=coef, intercept=calibrated_intercept)
    print(f"\nSaved calibrated weights to {ARTIFACTS_DIR / 'model.npz'}")
    print(f"(raw intercept {raw_intercept:.4f} calibrated to {calibrated_intercept:.4f} for threshold {threshold:.2f} -> 0.5)")


if __name__ == "__main__":
    sys.exit(main())
