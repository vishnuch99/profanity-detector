# ProfanityDetector

[![CI](https://github.com/vishnuch99/profanity-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/vishnuch99/profanity-detector/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![](https://jitpack.io/v/vishnuch99/profanity-detector.svg)](https://jitpack.io/#vishnuch99/profanity-detector)

Lightweight, on-device profanity/toxicity detection for Android. No
TensorFlow Lite, no ONNX, no native runtime, no cloud API — a tiny hashed
char-n-gram linear model, trained offline, scored with plain Kotlin
arithmetic at inference time.

```kotlin
val detector = ProfanityDetector.create(context)

val result = detector.isProfane("some text", context = listOf("earlier message"))
// result.isFlagged: Boolean
// result.confidence: Float in 0f..1f
```

## Why

Existing Android profanity filters are hardcoded word lists — trivially
beaten by "sh1t"-style substitution and offering no confidence score. Proper
ML-based toxicity models (BERT-family, TensorFlow Lite, ONNX Runtime Mobile)
solve that but drag in megabytes of native runtime before you've even loaded
a model.

This library takes a different tradeoff: character 3-5-grams hashed into a
fixed-size bucket space, scored against a linear model trained on ~1M
real-world labeled examples (Wikipedia talk-page comments, news-site
comments, and tweets — see [CREDITS.md](CREDITS.md)). The whole "model" is a
flat array of float weights, so there's no interpreter, no native library,
and no op-compatibility surface to worry about across devices — just a hash
and a dot product.

Catching leetspeak/obfuscation ("sh1t", "a$$hole") and elongation
("shiiiit") is a first-class goal — text is normalized (leetspeak
substitution, accent folding, collapsing repeated characters down to one)
before hashing, so evasive spellings collapse to the same features as the
base word.

## Curated wordlist override

The trained model is deliberately not the only safety net. Severe,
unambiguous slurs tend to be *under*-represented in moderation-scraped
training data — platforms already filter them out before the data is ever
collected — so the model's confidence on them can be low or unstable across
retrains. `ProfanityDetector` also checks input against a small curated
wordlist ([`training/always_flag_words.txt`](training/always_flag_words.txt))
and forces a flag (confidence floor 0.99) on a whole-token match, regardless
of the model's own score. Ordinary profanity ("fuck", "shit", "bitch", ...)
is deliberately *not* in that list — the model already handles those well;
ambiguous words with legitimate non-offensive meanings ("ass", "hell") are
deliberately left to the model's judgment rather than hardcoded.

```kotlin
// merge in app-specific terms (e.g. transliterated slurs) alongside the bundled list
val detector = ProfanityDetector.create(context, additionalFlaggedWords = setOf("chutiya"))

// see exactly what's active (bundled + additions) before deciding what else to add
detector.flaggedWords
```

## Size

- No native (`.so`) libraries.
- Bundled model: ~1MB (float32 weights over a 2^18-bucket hash space).
- No transitive runtime dependencies.

## Install

Via [JitPack](https://jitpack.io/#vishnuch99/profanity-detector):

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        maven { url = uri("https://jitpack.io") }
    }
}
```

```kotlin
// module build.gradle.kts
dependencies {
    implementation("com.github.vishnuch99:profanity-detector:<version>")
}
```

(Verified against the actual JitPack build output for this coordinate — JitPack's
multi-module namespacing, `com.github.<user>.<repo>:<module>:<tag>`, only kicks
in when more than one module in the repo publishes something. Only
`:profanitydetector` does here, so it collapses to the simple repo-level
coordinate above.)

(Maven Central publishing is planned — see the repo issues for status.)

## The `context` parameter

`isProfane` optionally takes earlier conversation messages. Each context
string is scored the same way as the target text but counts for less
(30% weight) toward the final confidence — useful for chat apps where a
short reply ("yeah totally") should still be flagged if it's clearly
following on from something profane.

## Sample app

`:sample` is a minimal Compose app — a text field, a context field, a
button, and the result. Run it from Android Studio or:

```
./gradlew :sample:installDebug
```

## How the model is trained

See [`training/`](training/) — a from-scratch, reproducible pipeline
(`fetch_data.py` → `train.py` → `export_model.py` / `export_wordlist.py`)
using only CC0-licensed, no-login-required datasets. No Kaggle account
needed.

## Known limitations

- **Letter-spaced evasion** ("f u c k you") isn't caught — char n-grams are
  built within whitespace-delimited tokens, so spacing out every letter
  defeats it. Not addressed in v1.
- **The linear model's confidence on individual words can shift noticeably
  between retrains**, even for words the underlying normalization didn't
  change, due to hash-bucket collisions across the 2^18-bucket space. The
  curated wordlist override above exists specifically to make severe terms
  robust to this; ordinary profanity has held up consistently across
  retrains so far, but this is a known characteristic of the hashing-trick
  approach worth knowing about if you retrain on your own data.

## License

Apache License 2.0 — see [LICENSE](LICENSE). Training data and prior-art
credits in [CREDITS.md](CREDITS.md).
