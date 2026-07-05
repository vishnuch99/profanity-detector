# `profanity_weights.bin` binary format

Little-endian throughout. This exact layout is read by
`ModelAsset.kt` in the Android library — if you change it, bump `VERSION`
and update both `export_model.py` and `ModelAsset.kt` together.

| offset | size (bytes)         | field          | notes                                  |
|--------|----------------------|----------------|-----------------------------------------|
| 0      | 4                    | magic          | ASCII `"PDW1"`                          |
| 4      | 4                    | version        | int32, currently `1`                    |
| 8      | 4                    | n_features     | int32, currently `262144` (2^18)        |
| 12     | 4                    | quantization   | int32, `0` = float32 (only mode in v1)  |
| 16     | `n_features * 4`     | weights        | float32[n_features], one per hash bucket |
| 16 + n_features*4 | 4         | intercept      | float32                                 |

`n_features`, `NGRAM_MIN`/`NGRAM_MAX` (3-5), and the FNV-1a hash function are
fixed constants shared between `training/hashing.py` and
`TextNormalizer.kt`/`HashedNGramScorer.kt` — they are not stored in the file
itself because both sides are versioned together in this repo.

A future `quantization = 1` mode is reserved for an int8-quantized variant
(scale + zero-point stored where `intercept` is, weights as int8) to shrink
the file further; not implemented in v1.
